import os
import glob
import json
import logging
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import cv2


# -----------------------------
# Utilities
# -----------------------------

# module-level logger
logger = logging.getLogger("Agent1")

def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def imread(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def imread_gray(path: str) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {path}")
    return img


def write_json(path: str, data):
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def read_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def bbox_xyxy_to_int(b):
    x1, y1, x2, y2 = b
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def mask_from_bbox(shape_hw: Tuple[int, int], bbox_xyxy) -> np.ndarray:
    h, w = shape_hw
    x1, y1, x2, y2 = bbox_xyxy_to_int(bbox_xyxy)
    x1 = np.clip(x1, 0, w - 1)
    x2 = np.clip(x2, 0, w - 1)
    y1 = np.clip(y1, 0, h - 1)
    y2 = np.clip(y2, 0, h - 1)
    m = np.zeros((h, w), dtype=np.uint8)
    m[y1 : y2 + 1, x1 : x2 + 1] = 255
    return m


def binarize(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = cv2.cvtColor(mask, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    return bw


def iou_binary(a: np.ndarray, b: np.ndarray) -> float:
    a = (a > 0).astype(np.uint8)
    b = (b > 0).astype(np.uint8)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union + 1e-6)


def draw_contour_overlay(img_bgr: np.ndarray, mask: np.ndarray, color=(0, 255, 0), thickness=2):
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ov = img_bgr.copy()
    cv2.drawContours(ov, cnts, -1, color, thickness)
    return ov


# ------------- VLM helper -------------
def _encode_image_to_dataurl(img_bgr: np.ndarray, max_side: int = 1024, quality: int = 85) -> str:
    h, w = img_bgr.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        img_bgr = cv2.resize(img_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("encode jpg failed")
    import base64

    b64 = base64.b64encode(enc.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


# ----------------------------
# Config
# ----------------------------
@dataclass
class Agent1Config:
    # 基础门槛（用于评估 mask 与 bbox 的一致性）
    iou_min: float = 0.40
    area_min: float = 0.30
    area_max: float = 1.20
    outside_max: float = 0.02
    comp_max: int = 2
    largest_comp_ratio_min: float = 0.85

    # 形态学与连通域过滤
    morph_open_iter: int = 1
    morph_close_iter: int = 0
    morph_kernel: int = 3
    min_comp_area_px: int = 20
    min_comp_area_frac: float = 0.005

    # outside 计算时 bbox 轻度扩张
    outside_pad_px: int = 3

    # VLM：单一且完整物体（可选）
    run_vlm: bool = False
    vlm_model: str = "zai-org/GLM-4.5V"
    vlm_endpoint: str = "https://api.siliconflow.cn/v1/chat/completions"

    # 硬装/背景平面过滤 —— 仅保留 VLM；规则默认关闭
    enable_fixture_filter_rules: bool = False
    enable_fixture_filter_vlm: bool = True
    fixture_rules_score_thresh: float = 2.0

    # 规则阈值（如开启规则时使用）
    lap_var_thresh: float = 40.0
    rect_iou_min_for_plane: float = 0.85
    bbox_fill_ratio_min_for_plane: float = 0.80
    bbox_area_ratio_min_for_plane: float = 0.50
    image_border_touch_frac_min: float = 0.05


# ----------------------------
# VLM checks
# ----------------------------
def vlm_semantic_check(overlay_img_bgr: np.ndarray, bbox_xyxy, cfg: Agent1Config):
    """
    判定"红色轮廓 + bbox 内是否为单一且完整物体"。True=通过；False=不通过。
    无 API/requests → 放行（True, "no_api_key"/"requests_not_installed"），避免误杀。
    """
    # api_key = os.environ.get("SILICONFLOW_API_KEY", "")
    api_key = "sk-snngjorhikaaqmodsyiqotlnbqmybkwcnwoqenokoqvqjnfx"
    if not api_key:
        return False, "no_api_key"
    try:
        import requests
    except Exception:
        return False, "requests_not_installed"

    data_url = _encode_image_to_dataurl(overlay_img_bgr)
    bbox_txt = f"[{float(bbox_xyxy[0]):.1f},{float(bbox_xyxy[1]):.1f},{float(bbox_xyxy[2]):.1f},{float(bbox_xyxy[3]):.1f}]"
    user_text = (
        "You are a strict segmentation judge.\n"
        "Consider ONLY the red contour within the given bounding box.\n"
        f"Bounding box (xyxy pixels): {bbox_txt}\n"
        "Answer JSON only: {\"is_single_object\": bool, \"is_complete\": bool, \"reason\": string}"
    )

    payload = {
        "model": cfg.vlm_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": 0.0,
        # 移除不支持的JSON模式设置
    }

    try:
        logger.debug("[VLM] 发送请求到 %s，模型: %s", cfg.vlm_endpoint, cfg.vlm_model)
        resp = requests.post(
            cfg.vlm_endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
        )
        if resp.status_code != 200:
            error_detail = f"HTTP {resp.status_code}"
            try:
                error_json = resp.json()
                error_detail += f": {error_json}"
                logger.error("[VLM] API错误响应: %s", error_json)
            except:
                error_detail += f": {resp.text}"
                logger.error("[VLM] API错误响应文本: %s", resp.text)
            logger.error("[VLM] 请求失败 - 状态码: %d, 响应头: %s", resp.status_code, dict(resp.headers))
            return False, f"vlm_http_{resp.status_code}"
        
        js = resp.json()
        logger.debug("[VLM] API成功响应: %s", js)
        out_txt = js.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        
        # 尝试解析JSON响应，如果失败则进行文本解析
        try:
            verdict = json.loads(out_txt)
            ok = bool(verdict.get("is_single_object", False) and verdict.get("is_complete", False))
            logger.info("[VLM] 解析结果: %s, 原因: %s", str(ok), verdict.get("reason", "ok"))
            return ok, verdict.get("reason", "ok")
        except json.JSONDecodeError:
            # 如果JSON解析失败，尝试从文本中提取信息
            logger.warning("[VLM] JSON解析失败，尝试文本解析: %s", out_txt)
            text_lower = out_txt.lower()
            if "true" in text_lower and ("single" in text_lower or "complete" in text_lower):
                return True, "text_parsed_positive"
            elif "false" in text_lower:
                return False, "text_parsed_negative"
            else:
                return False, f"parse_failed: {out_txt[:100]}"
                
    except Exception as e:
        logger.error("[VLM] 请求异常: %s", str(e), exc_info=True)
        return False, f"vlm_except_{type(e).__name__}"


def vlm_fixture_check(overlay_img_bgr: np.ndarray, bbox_xyxy, cfg: Agent1Config):
    """
    判定"是否为硬装/背景平面（墙/地/天花/台面/大窗/大门/大地毯等）"。True=硬装（应剔除）；False=非硬装（可保留）。
    无 API/requests → (False, "no_api_key"/"requests_not_installed")，即不剔除。
    """
    # api_key = os.environ.get("SILICONFLOW_API_KEY", "")
    api_key = "sk-snngjorhikaaqmodsyiqotlnbqmybkwcnwoqenokoqvqjnfx"
    if not api_key:
        return False, "no_api_key"
    try:
        import requests
    except Exception:
        return False, "requests_not_installed"

    data_url = _encode_image_to_dataurl(overlay_img_bgr)
    bbox_txt = f"[{float(bbox_xyxy[0]):.1f},{float(bbox_xyxy[1]):.1f},{float(bbox_xyxy[2]):.1f},{float(bbox_xyxy[3]):.1f}]"
    user_text = (
        "You are a strict visual inspector for architectural elements.\n"
        "IMPORTANT: Only classify as FIXTURE (true) if the object is a PERMANENT structural element that cannot be moved:\n"
        "- TRUE fixtures: walls, floors, ceilings, built-in cabinets, windows, doors, countertops, large tiles, permanent stairs\n"
        "- FALSE (NOT fixtures): furniture, lamps, chairs, tables, decorations, appliances, movable objects\n"
        "\n"
        "Considering ONLY the red contour region inside the bounding box, decide whether it is a fixed structural fixture "
        "or a movable object. Lamps and furniture should be classified as NOT fixtures.\n"
        f"Bounding box (xyxy pixels): {bbox_txt}\n"
        "Answer JSON only: {\"is_fixture\": bool, \"label\": string, \"reason\": string}"
    )

    payload = {
        "model": cfg.vlm_model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        "temperature": 0.0,
        # 移除不支持的JSON模式设置
    }

    try:
        logger.debug("[VLM] 发送硬装检查请求到 %s，模型: %s", cfg.vlm_endpoint, cfg.vlm_model)
        resp = requests.post(
            cfg.vlm_endpoint,
            json=payload,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
        )
        if resp.status_code != 200:
            error_detail = f"HTTP {resp.status_code}"
            try:
                error_json = resp.json()
                error_detail += f": {error_json}"
                logger.error("[VLM] 硬装检查API错误响应: %s", error_json)
            except:
                error_detail += f": {resp.text}"
                logger.error("[VLM] 硬装检查API错误响应文本: %s", resp.text)
            logger.error("[VLM] 硬装检查请求失败 - 状态码: %d, 响应头: %s", resp.status_code, dict(resp.headers))
            return False, f"vlm_http_{resp.status_code}"
        
        js = resp.json()
        logger.debug("[VLM] 硬装检查API成功响应: %s", js)
        out_txt = js.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        
        # 尝试解析JSON响应，如果失败则进行文本解析
        try:
            verdict = json.loads(out_txt)
            is_fixture = bool(verdict.get("is_fixture", False))
            logger.info("[VLM] 硬装检查结果: %s, 标签: %s, 原因: %s", 
                       str(is_fixture), verdict.get("label", ""), verdict.get("reason", "ok"))
            return is_fixture, verdict.get("reason", "ok")
        except json.JSONDecodeError:
            # 如果JSON解析失败，尝试从文本中提取信息
            logger.warning("[VLM] 硬装检查JSON解析失败，尝试文本解析: %s", out_txt)
            text_lower = out_txt.lower()
            # 改进的文本解析逻辑，避免误判灯具为硬装
            if "true" in text_lower and any(word in text_lower for word in ["wall", "floor", "ceiling", "built-in", "permanent", "structural"]):
                return True, "text_parsed_fixture"
            elif "false" in text_lower or any(word in text_lower for word in ["lamp", "light", "furniture", "movable", "not fixture"]):
                return False, "text_parsed_not_fixture"
            else:
                # 默认情况下，如果不确定，倾向于不判定为硬装（保留更多物体）
                logger.info("[VLM] 文本解析不确定，默认不判定为硬装: %s", out_txt[:100])
                return False, f"text_parsed_uncertain: {out_txt[:100]}"
                
    except Exception as e:
        logger.error("[VLM] 硬装检查请求异常: %s", str(e), exc_info=True)
        return False, f"vlm_except_{type(e).__name__}"


# ----------------------------
# Fixture / Plane heuristics (可选)
# ----------------------------
def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def minarearect_mask(mask: np.ndarray) -> np.ndarray:
    cnts, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return np.zeros_like(mask)
    cnt = max(cnts, key=cv2.contourArea)
    rect = cv2.minAreaRect(cnt)
    box = cv2.boxPoints(rect).astype(np.int32)
    rect_mask = np.zeros_like(mask, dtype=np.uint8)
    cv2.fillPoly(rect_mask, [box], 255)
    return rect_mask


def image_border_touch_frac(mask: np.ndarray) -> float:
    h, w = mask.shape[:2]
    border = np.zeros_like(mask, dtype=np.uint8)
    border[0, :] = 255
    border[h - 1, :] = 255
    border[:, 0] = 255
    border[:, w - 1] = 255
    touch = np.logical_and(mask > 0, border > 0).sum()
    total = (mask > 0).sum() + 1e-6
    return float(touch) / float(total)


def bbox_fill_ratio(mask: np.ndarray, bbox_xyxy) -> Tuple[float, float]:
    h, w = mask.shape[:2]
    x1, y1, x2, y2 = bbox_xyxy_to_int(bbox_xyxy)
    x1 = np.clip(x1, 0, w - 1)
    x2 = np.clip(x2, 0, w - 1)
    y1 = np.clip(y1, 0, h - 1)
    y2 = np.clip(y2, 0, h - 1)
    bbox_area = float((y2 - y1 + 1) * (x2 - x1 + 1))
    img_area = float(h * w)
    if bbox_area <= 0:
        return 0.0, 0.0
    inside = np.zeros_like(mask, dtype=np.uint8)
    inside[y1 : y2 + 1, x1 : x2 + 1] = 255
    mask_in_bbox = np.logical_and(mask > 0, inside > 0).sum()
    fill_ratio = float(mask_in_bbox) / float(bbox_area)
    bbox_img_ratio = float(bbox_area) / float(img_area + 1e-6)
    return fill_ratio, bbox_img_ratio


def fixture_rules_score(img_bgr: np.ndarray, mask: np.ndarray, bbox_xyxy, cfg: Agent1Config):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

    lap_var = laplacian_variance(gray)
    smooth_flag = lap_var < cfg.lap_var_thresh

    rect_mask = minarearect_mask(mask)
    rect_iou = iou_binary(mask, rect_mask)

    fill_ratio, bbox_img_ratio = bbox_fill_ratio(mask, bbox_xyxy)
    touch_frac = image_border_touch_frac(mask)

    score, reasons = 0.0, []
    if smooth_flag:
        score += 1.0
        reasons.append(f"low_texture(lap_var={lap_var:.1f}<{cfg.lap_var_thresh})")
    if rect_iou >= cfg.rect_iou_min_for_plane:
        score += 1.0
        reasons.append(f"rect_like(IoU={rect_iou:.2f}>={cfg.rect_iou_min_for_plane})")
    if (fill_ratio >= cfg.bbox_fill_ratio_min_for_plane) and (bbox_img_ratio >= cfg.bbox_area_ratio_min_for_plane):
        score += 1.0
        reasons.append(f"bbox_filled(fill={fill_ratio:.2f}, bbox/img={bbox_img_ratio:.2f})")
    if touch_frac >= cfg.image_border_touch_frac_min:
        score += 0.5
        reasons.append(f"touch_border(frac={touch_frac:.2f})")

    details = dict(
        lap_var=lap_var,
        rect_iou=rect_iou,
        fill_ratio=fill_ratio,
        bbox_img_ratio=bbox_img_ratio,
        touch_frac=touch_frac,
    )
    return score, reasons, details


# ----------------------------
# Morphology & CC filtering
# ----------------------------
def apply_morphology(m: np.ndarray, cfg: Agent1Config) -> np.ndarray:
    if cfg.morph_kernel <= 1 or (cfg.morph_open_iter <= 0 and cfg.morph_close_iter <= 0):
        return m
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.morph_kernel, cfg.morph_kernel))
    out = m.copy()
    if cfg.morph_open_iter > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=cfg.morph_open_iter)
    if cfg.morph_close_iter > 0:
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=cfg.morph_close_iter)
    return out


def connected_components_filtered(mask: np.ndarray, min_area_px: int, min_area_frac: float) -> Tuple[int, float]:
    """仅统计面积 >= max(min_area_px, min_area_frac * total_mask_area) 的有效连通域；返回 (count, largest_ratio)"""
    m = (mask > 0).astype(np.uint8)
    total = int(m.sum())
    if total == 0:
        return 0, 0.0
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if num_labels <= 1:
        return 0, 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    thresh = max(min_area_px, int(min_area_frac * total))
    valid = areas >= thresh
    valid_areas = areas[valid]
    count = int(valid.sum())
    largest = int(valid_areas.max()) if count > 0 else 0
    return count, (largest + 1e-6) / (total + 1e-6)


# ----------------------------
# Main
# ----------------------------
def agent1_validate(obj_dir: str, cfg: Agent1Config):
    bbox_dir = os.path.join(obj_dir, "draw_2d_bbox")
    mask_dir = os.path.join(obj_dir, "single_img_mask")
    img_dir = os.path.join(obj_dir, "raw_jpg")

    out_dir = os.path.join(obj_dir, "agents", "agent1")
    ensure_dir(out_dir)
    ensure_dir(os.path.join(out_dir, "debug"))

    results = {}
    passed = []

    logger.info("[Agent1] 开始验证: obj_dir=%s", obj_dir)
    logger.debug(
        "[Agent1] 目录: img_dir=%s, bbox_dir=%s, mask_dir=%s, out_dir=%s",
        img_dir,
        bbox_dir,
        mask_dir,
        out_dir,
    )

    for img_path in sorted(glob.glob(os.path.join(img_dir, "*.jpg"))):
        ts = os.path.splitext(os.path.basename(img_path))[0]
        jpath = os.path.join(bbox_dir, f"{ts}_bbox.json")
        if not os.path.exists(jpath):
            logger.warning("[Agent1] 跳过 %s: 缺少 bbox json (%s)", ts, jpath)
            continue
        js = read_json(jpath)
        bbox = js.get("bbox_scaled_xyxy") or js.get("bbox_src_xyxy")
        if bbox is None:
            logger.warning("[Agent1] 跳过 %s: %s 内无 bbox", ts, jpath)
            continue
        bbox = [float(x) for x in bbox]

        mask_path = os.path.join(mask_dir, f"{ts}_mask.png")
        if not os.path.exists(mask_path):
            logger.warning("[Agent1] 跳过 %s: 缺少 mask (%s)", ts, mask_path)
            continue

        img = imread(img_path)
        h, w = img.shape[:2]
        m_raw = binarize(imread_gray(mask_path))
        m = apply_morphology(m_raw, cfg)

        logger.debug(
            "[Agent1] %s: 图像尺寸(h=%d,w=%d), bbox=%.1f,%.1f,%.1f,%.1f, 原始掩码像素=%d",
            ts,
            h,
            w,
            bbox[0],
            bbox[1],
            bbox[2],
            bbox[3],
            int((m_raw > 0).sum()),
        )

        # 仅使用 VLM 进行判定
        vlm_ok = True
        vlm_reason = "skipped"
        if cfg.run_vlm:
            ov = draw_contour_overlay(img, m, (0, 0, 255), 2)
            vlm_ok, vlm_reason = vlm_semantic_check(ov, bbox, cfg)
            logger.info("[Agent1] %s: VLM 单一且完整判定=%s, 原因=%s", ts, str(vlm_ok), vlm_reason)

        fixture_by_vlm = False
        fixture_vlm_reason = "skipped"
        if cfg.enable_fixture_filter_vlm:
            ov2 = draw_contour_overlay(img, m, (0, 0, 255), 2)
            fixture_by_vlm, fixture_vlm_reason = vlm_fixture_check(ov2, bbox, cfg)
            logger.info(
                "[Agent1] %s: VLM 硬装判定=%s, 原因=%s",
                ts,
                str(fixture_by_vlm),
                fixture_vlm_reason,
            )

        decision = bool(vlm_ok) and (not bool(fixture_by_vlm))
        logger.info(
            "[Agent1] %s: 最终决策=%s (vlm_ok=%s, fixture_by_vlm=%s)",
            ts,
            str(decision),
            str(vlm_ok),
            str(fixture_by_vlm),
        )

        # 记录（精简，仅保留 VLM 相关）
        rec = {
            "bbox": bbox,
            "vlm_ok": bool(vlm_ok),
            "vlm_reason": vlm_reason,
            "fixture_by_vlm": bool(fixture_by_vlm),
            "fixture_vlm_reason": fixture_vlm_reason,
            "decision": bool(decision),
        }
        results[ts] = rec

        if decision:
            passed.append(ts)

        # debug 可视化
        x1, y1, x2, y2 = bbox_xyxy_to_int(bbox)
        dbg = draw_contour_overlay(img, m, (0, 0, 255), 2)
        cv2.rectangle(dbg, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.imwrite(os.path.join(out_dir, "debug", f"{ts}_judge.png"), dbg)

    write_json(os.path.join(out_dir, "metrics.json"), results)
    with open(os.path.join(out_dir, "passed.txt"), "w") as f:
        for ts in passed:
            f.write(f"{ts}\n")

    logger.info("[Agent1] %s: 通过 %d/%d", obj_dir, len(passed), len(results))


__all__ = [
    "Agent1Config",
    "agent1_validate",
    "vlm_fixture_check",
    "vlm_semantic_check",
]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Agent1: bbox-mask一致性 + VLM硬装过滤")
    parser.add_argument("--obj_dir", type=str, required=True, help="对象目录，包含 raw_jpg / draw_2d_bbox / single_img_mask")
    parser.add_argument("--run_vlm", action="store_true", help="是否启用 VLM 的单一且完整物体判定")
    parser.add_argument("--no_vlm_fixture", action="store_true", help="禁用 VLM 硬装过滤（默认启用）")
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"],
        help="日志等级",
    )
    args = parser.parse_args()

    # api_key = os.environ.get("SILICONFLOW_API_KEY", "")
    api_key = "sk-snngjorhikaaqmodsyiqotlnbqmybkwcnwoqenokoqvqjnfx"
    if not api_key:
        raise RuntimeError("SILICONFLOW_API_KEY 未设置，VLM 必须启用且需要密钥")

    # 配置日志
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg = Agent1Config(
        run_vlm=bool(args.run_vlm),
        enable_fixture_filter_rules=False,
        enable_fixture_filter_vlm=not bool(args.no_vlm_fixture),
    )
    base_dir = "/root/autodl-tmp/hubin/ml-cubifyanything/data/organize_with_objid"
    for obj_dir in os.listdir(base_dir):
        if not os.path.isdir(os.path.join(base_dir, obj_dir)):
            continue
        if not os.path.exists(os.path.join(base_dir, obj_dir, "draw_2d_bbox")):
            continue
        if not os.path.exists(os.path.join(base_dir, obj_dir, "single_img_mask")):
            continue
        args.obj_dir = os.path.join(base_dir, obj_dir)
        agent1_validate(args.obj_dir, cfg)
