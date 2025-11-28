from __future__ import annotations

import os
import json
from typing import Optional, List, Dict, Any, Tuple
import shutil

import cv2
import numpy as np
import torch
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from pipeline_utils import get_logger


_MODEL_CACHE: Dict[str, Any] = {
    "model": None,
    "processor": None,
    "model_id": None,
    "device": None,
}


def _load_vlm_if_needed(model_id: str, device: str) -> None:
    """加载/复用 Qwen VLM 模型

    输入:
    - model_id: 模型标识，例如 "Qwen/Qwen2.5-VL-7B-Instruct"
    - device: 推理设备（"cuda" 或 "cpu"）

    输出:
    - 无显式返回。模型与处理器缓存在模块级全局变量 _MODEL_CACHE 中。

    用途:
    - 在同一进程内复用模型，避免重复加载带来的开销。
    """
    logger = get_logger("stage_vlm")
    cached_model_id = _MODEL_CACHE.get("model_id")
    cached_device = _MODEL_CACHE.get("device")
    if _MODEL_CACHE["model"] is not None and cached_model_id == model_id and cached_device == device:
        return
    logger.info("loading VLM model: %s on device=%s", model_id, device)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_id)
    _MODEL_CACHE["model"] = model
    _MODEL_CACHE["processor"] = processor
    _MODEL_CACHE["model_id"] = model_id
    _MODEL_CACHE["device"] = device


def preload_vlm(model_id: str, device: str) -> None:
    """在当前进程内预加载并缓存 VLM 模型

    输入:
    - model_id: 模型标识
    - device: 设备

    输出: 无

    用途: 避免在每个 scene/图像内重复加载权重，减少开销
    """
    _load_vlm_if_needed(model_id, device)


def _default_prompt() -> str:
    """返回简化的默认提示词，专注于语义理解和遮挡判断
    
    - 图像#1：原始输入图（raw image）
    - 图像#2：对应的已分割并保留前景的"masked图"（即用分割结果将背景置零后的图像）
    
    要求模型基于语义理解和遮挡情况判定该视图对3D重建的价值
    """
    return (
        """
任务：给出两个输入图像（图像#1为原图，图像#2为分割后的masked图），评估该视图用于3D重建的质量。

评估维度：
1) 物体识别：能否清楚识别出具体的物体类别？
2) 完整性：物体是否完整，有无被遮挡、裁切或缺失重要部分？
3) 分割质量：masked图中的分割是否准确，有无明显的背景泄漏或前景遗漏？
4) 视角质量：物体在画面中的位置和大小是否适合3D重建？

评分规则：
- view_score (0-100)：综合质量评分
- 无法识别物体类别时，view_score = 0
- 物体被严重遮挡或裁切时，view_score ≤ 30
- 分割质量很差（大量背景泄漏或前景缺失）时，view_score ≤ 40

请严格输出JSON格式：
{
  "view_score": int,
  "recognized_category": string,
  "recognition_confidence": int,
  "is_incomplete": boolean,
  "incompleteness_details": null | {
    "inferred_cause": string,
    "description": string
  },
  "segmentation_quality": string,
  "notes": string
}

仅返回JSON，不要额外解释。
"""
    ).strip()


## 注意：按用户要求，取消“尽力解析”逻辑，仅接受纯JSON输出


def _ensure_dir(path: str) -> None:
    """确保目录存在

    输入: path 目标目录
    输出: 无
    用途: 简化目录创建
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _compute_mask_stats(image: np.ndarray, mask_resized: np.ndarray) -> Dict[str, Any]:
    """从原图与掩码计算几何/清晰度统计，供 VLM 参考与用于删除/评分决策。

    返回字段（尽量简洁稳健）：
      - width, height: 原图尺寸
      - area_mask: 掩码前景像素数
      - coverage_percentage: 面积占比 0–100
      - bbox: [xmin, ymin, xmax, ymax]
      - center: [cx, cy] 掩码重心（像素）
      - center_offset_ratio: 重心到图像中心的归一化距离（0中心，1≈角落）
      - edge_touch: 是否有掩码触达边界
      - edge_touch_sides: ["left","right","top","bottom"] 中的若干
      - edge_touch_ratio: 触边像素数 / 掩码像素数（0–1）
      - blur_variance: Laplacian 方差（数值越大越清晰）
    """
    h, w = image.shape[:2]
    fg = (mask_resized > 0)
    area_mask = int(np.count_nonzero(fg))
    coverage_percentage = float(area_mask) / float(max(1, w * h)) * 100.0

    # bbox
    ys, xs = np.where(fg)
    if len(xs) == 0:
        bbox = [0, 0, 0, 0]
        cx = cy = 0.0
        center_offset_ratio = 1.0
    else:
        xmin, xmax = int(xs.min()), int(xs.max())
        ymin, ymax = int(ys.min()), int(ys.max())
        bbox = [xmin, ymin, xmax, ymax]
        cx = float(xs.mean())
        cy = float(ys.mean())
        # 归一化中心偏移：以图对角线一半为尺度
        dx = (cx - (w - 1) / 2.0)
        dy = (cy - (h - 1) / 2.0)
        norm = ((w ** 2 + h ** 2) ** 0.5) * 0.5
        center_offset_ratio = float((dx ** 2 + dy ** 2) ** 0.5 / max(1e-6, norm))

    # 边界触达统计
    left_touch = bool(np.any(fg[:, 0])) if w > 0 else False
    right_touch = bool(np.any(fg[:, w - 1])) if w > 1 else False
    top_touch = bool(np.any(fg[0, :])) if h > 0 else False
    bottom_touch = bool(np.any(fg[h - 1, :])) if h > 1 else False
    sides: List[str] = []
    if left_touch:
        sides.append("left")
    if right_touch:
        sides.append("right")
    if top_touch:
        sides.append("top")
    if bottom_touch:
        sides.append("bottom")
    edge_touch = bool(len(sides) > 0)
    # 触边像素总数（四条边去重合计）
    border_mask = np.zeros_like(fg, dtype=bool)
    if w > 0:
        border_mask[:, 0] |= fg[:, 0]
    if w > 1:
        border_mask[:, w - 1] |= fg[:, w - 1]
    if h > 0:
        border_mask[0, :] |= fg[0, :]
    if h > 1:
        border_mask[h - 1, :] |= fg[h - 1, :]
    edge_cnt = int(np.count_nonzero(border_mask))
    edge_touch_ratio = float(edge_cnt) / float(max(1, area_mask))

    # 清晰度（仅在前景区域统计）
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    except Exception:
        gray = image[..., 0]
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    if area_mask > 0:
        blur_variance = float(lap[fg].var()) if np.any(fg) else float(lap.var())
    else:
        blur_variance = float(lap.var())

    return {
        "width": int(w),
        "height": int(h),
        "area_mask": int(area_mask),
        "coverage_percentage": float(coverage_percentage),
        "bbox": [int(v) for v in bbox],
        "center": [float(cx), float(cy)],
        "center_offset_ratio": float(center_offset_ratio),
        "edge_touch": bool(edge_touch),
        "edge_touch_sides": sides,
        "edge_touch_ratio": float(edge_touch_ratio),
        "blur_variance": float(blur_variance),
    }


def _build_advanced_prompt(stats: Dict[str, Any], extra_hint: Optional[str]) -> str:
    """构造增强型提示词：
    - 要求输出新字段：边界完整性、语义标签/硬装标记、遮挡细节、更差异化评分
    - 同时保留原有兼容字段（seg_quality/view_geometry/sharpness/view_score 等）
    - 将预计算统计（stats）注入，要求模型结合与纠偏
    """
    baseline = (
        """
你是一名严谨的视觉质检与语义分析助手。现在有两张图：
- 图像#1：原图（raw）
- 图像#2：masked图（只保留目标前景像素，背景为黑）

请结合 masked 的几何统计（如下所示的 PRECOMPUTED_STATS）与你对图像的理解，完成以下任务，并严格输出一个 JSON（仅 JSON，不要多余文本）。

任务清单：
1) 边界完整性（edge_incomplete）：判断目标是否因为触达图像边缘而不完整。给出：
   - touches_edge: boolean（是否触边）
   - touch_sides: ["left","right","top","bottom"]
   - edge_touch_ratio: float 0–1（触边像素/前景像素）
   - should_delete_edge: boolean（若触边导致物体明显不完整且不居中，置 true）
   - reason_edge: string（简述原因）

2) 语义标签（semantic_tags）与硬装识别（is_hard_fixture）：
   - 输出 main_category: string（主要类别）
   - 输出 semantic_tags: string[]（可包含多标签）
   - is_hard_fixture: boolean（stair/ceiling/wall/floor/column/door/window/tile/countertop 等固定硬装记为 true）
   - reason_fixture: string（理由）
   - should_delete_fixture: boolean（若为硬装，置 true）

3) 遮挡细节（occlusion）：
   - is_occluded: boolean
   - severity: "none"|"minor"|"moderate"|"severe"
   - description: string（被什么遮挡、遮到哪里、占比大致多少）

4) 更差异化质量评分（quality_plus）：结合语义与画质，细化区分：
   - 提供：pixel_area、coverage_percentage、center_offset_ratio、blur_variance
   - 产出：size_score、centeredness_score、sharpness_score（整数 0–100）
   - 根据以下参考严格合成 total_score（整数 0–100）：
       total_score = round(0.5*size_score + 0.3*centeredness_score + 0.2*sharpness_score)
     其中：
       • 目标过小(coverage<5%)或过大(>90%)，size_score≤35。
       • 重心偏移>=0.35 强扣分（centeredness_score ≤40），偏移<0.1 记≥85。
       • blur_variance 低（如 <100）sharpness_score≤30；高（>2000）≥90。
     若 is_hard_fixture 或 should_delete_edge 为 true，则 total_score 的上限为 40（用于后续过滤）。

5) 兼容字段（compat，与历史打分兼容）：
   - is_incomplete, seg_quality_score, view_geometry_score, sharpness_score, view_score,
     coverage_percentage, missing_percentage, leakage_percentage, boundary_quality,
     recognized_category, recognition_confidence, incompleteness_details
   这些字段请按你对图像的判断输出，并参考 PRECOMPUTED_STATS 进行校准，取保守下界。

删除建议（总决策）：
   - 若 should_delete_edge 或 should_delete_fixture 为 true，则 delete_decision.should_delete=true，并写明 reasons。

PRECOMPUTED_STATS（基于掩码的客观统计，仅供参考并用于量纲统一）：
"""
    ).strip()

    # 将 stats 以紧凑 JSON 放入提示，避免过长
    try:
        stats_json = json.dumps(stats, ensure_ascii=False)
    except Exception:
        stats_json = str(stats)

    schema = (
        """

请仅输出以下结构的 JSON（字段都要给出，数值字段用合适的整数/浮点）：
{
  "edge_check": {
    "touches_edge": boolean,
    "touch_sides": string[],
    "edge_touch_ratio": number,
    "should_delete_edge": boolean,
    "reason_edge": string
  },
  "semantic": {
    "main_category": string,
    "semantic_tags": string[],
    "is_hard_fixture": boolean,
    "reason_fixture": string,
    "should_delete_fixture": boolean
  },
  "occlusion": {
    "is_occluded": boolean,
    "severity": "none"|"minor"|"moderate"|"severe",
    "description": string
  },
  "quality_plus": {
    "pixel_area": int,
    "coverage_percentage": number,
    "center_offset_ratio": number,
    "blur_variance": number,
    "size_score": int,
    "centeredness_score": int,
    "sharpness_score": int,
    "total_score": int
  },
  "compat": {
    "is_incomplete": boolean,
    "seg_quality_score": int,
    "view_geometry_score": int,
    "sharpness_score": int,
    "view_score": int,
    "coverage_percentage": number,
    "missing_percentage": number,
    "leakage_percentage": number,
    "boundary_quality": int,
    "recognized_category": string,
    "recognition_confidence": int,
    "incompleteness_details": null | {
      "inferred_cause": string,
      "description": string
    }
  },
  "delete_decision": {
    "should_delete": boolean,
    "reasons": string[]
  }
}
仅返回 JSON，不要解释或多余内容。
"""
    ).strip()

    extra = ("\n\n补充提示：\n" + str(extra_hint).strip()) if extra_hint else ""
    return f"{baseline}\n{stats_json}{extra}\n{schema}"


def _evaluate_batch(
    image_paths: List[str],
    mask_paths: List[str],
    masked_dir: str,
    score_dir: str,
    prompt: str,
    device: str,
) -> int:
    """批量评估并输出 JSON
    
    输入:
    - image_paths: 原始图路径列表
    - mask_paths: 同名遮罩 PNG 路径列表
    - masked_dir: 输出遮罩后图像目录
    - score_dir: 输出结果 JSON 目录
    - prompt: 提示词
    - device: 推理设备
    
    输出: 成功处理的样本数量
    """
    logger = get_logger("stage_vlm")

    # 读取与预处理，过滤全黑/无前景的样本
    prepared: List[Dict[str, Any]] = []
    for img_path, msk_path in zip(image_paths, mask_paths):
        image = cv2.imread(img_path)
        if image is None:
            logger.warning("read image failed: %s", img_path)
            continue
        mask = cv2.imread(msk_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            logger.warning("read mask failed: %s", msk_path)
            continue
        h, w = image.shape[:2]
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        masked = image.copy()
        masked[mask_resized == 0] = 0
        if not np.any(mask_resized > 0) or not np.any(masked):
            logger.info("skip black masked image: %s (no foreground)", img_path)
            continue
        stem = os.path.splitext(os.path.basename(img_path))[0]
        
        prepared.append({
            "stem": stem,
            "masked": masked,
            "img_path": img_path,
        })

    if len(prepared) == 0:
        return 0

    _ensure_dir(masked_dir)
    _ensure_dir(score_dir)

    # 加载模型
    if _MODEL_CACHE["model"] is None or _MODEL_CACHE["processor"] is None:
        _load_vlm_if_needed(_MODEL_CACHE["model_id"] or "Qwen/Qwen2.5-VL-7B-Instruct", device)
    model = _MODEL_CACHE["model"]
    processor = _MODEL_CACHE["processor"]

    success = 0
    for item in prepared:
        masked_path = os.path.join(masked_dir, item["stem"] + ".png")
        cv2.imwrite(masked_path, item["masked"])

        # 构造消息：原图 + masked图
        single_messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": item["img_path"]},
                {"type": "image", "image": masked_path},
                {"type": "text", "text": prompt},
            ],
        }]
        
        text_ctx = processor.apply_chat_template(single_messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(single_messages)
        inputs = processor(text=[text_ctx], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
        if device.startswith("cuda") and torch.cuda.is_available():
            inputs = {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in inputs.items()}

        generated_ids = model.generate(**inputs)
        in_ids = inputs["input_ids"][0]
        out_ids = generated_ids[0]
        trimmed = out_ids[len(in_ids):]
        output_text = processor.batch_decode([trimmed], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        # 解析JSON
        parsed = None
        try:
            parsed = json.loads(output_text)
        except Exception:
            parsed = None
            
        out_json_path = os.path.join(score_dir, item["stem"] + ".json")
        with open(out_json_path, "w", encoding="utf-8") as f:
            if isinstance(parsed, dict):
                json.dump(parsed, f, ensure_ascii=False, indent=2)
                vs = parsed.get("view_score", "-")
                logger.info("saved score json: %s view_score=%s", out_json_path, vs)
            else:
                # 模型未返回合法JSON时的处理
                json.dump({"error": "non_json_output", "raw_output": output_text}, f, ensure_ascii=False, indent=2)
                logger.warning("non-JSON output at: %s", out_json_path)
        success += 1

    return success



def run_vlm_for_scene(
    scene_dir: str,
    out_dir_name: str = "vlm_eval",
    device: str = "cuda",
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    prompt_text: Optional[str] = None,
    mask_source: str = "d_818_geo_fused_masks",
    max_images_per_object: int = 20,
) -> None:
    """对单个 scene 进行 VLM 评估

    输入:
    - scene_dir: 场景目录。内部可直接是对象目录，或包含多个对象子目录
    - out_dir_name: 输出根目录名（位于对象目录下），包含 masked_image 与 masked_image_score 子目录；开始处理前会清空该目录
    - device: 推理设备
    - model_id: 模型标识
    - prompt_text: 自定义提示词（可选），为空则用默认提示词
    - mask_source: 遮罩来源目录名（如 "d_818_geo_fused_masks"、"sam_mask"、"sam_mask_sam2"）
    - max_images_per_object: 每个对象最多评估的图像数量（<=0 表示不限制）

    输出:
    - 无显式返回。各对象目录内生成:
        <obj_dir>/<out_dir_name>/masked_image/*.png
        <obj_dir>/<out_dir_name>/masked_image_score/*.json

    用途:
    - 与多 GPU 分片 worker 配合，实现按 scene 粒度评估
    """
    logger = get_logger("stage_vlm")

    _MODEL_CACHE["model_id"] = model_id
    _MODEL_CACHE["device"] = device

    if prompt_text is None or len(str(prompt_text).strip()) == 0:
        prompt_text = _default_prompt()

    def find_object_dirs(root_dir: str) -> List[str]:
        if os.path.isdir(os.path.join(root_dir, "raw_jpg")) and os.path.isdir(
            os.path.join(root_dir, mask_source)
        ):
            return [root_dir]
        dirs = []
        for name in sorted(os.listdir(root_dir)):
            p = os.path.join(root_dir, name)
            if not os.path.isdir(p):
                continue
            if os.path.isdir(os.path.join(p, "raw_jpg")) and os.path.isdir(os.path.join(p, mask_source)):
                dirs.append(p)
        return dirs

    obj_dirs = find_object_dirs(scene_dir)
    logger.info("VLM evaluating scene=%s objects=%d", scene_dir, int(len(obj_dirs)))

    for obj_dir in obj_dirs:
        raw_dir = os.path.join(obj_dir, "raw_jpg")
        mask_dir = os.path.join(obj_dir, mask_source)
        out_base_dir = os.path.join(obj_dir, out_dir_name)
        masked_dir = os.path.join(out_base_dir, "masked_image")
        score_dir = os.path.join(out_base_dir, "masked_image_score")

        # 清空旧输出目录，确保结果不混入历史文件
        if os.path.isdir(out_base_dir):
            try:
                shutil.rmtree(out_base_dir)
                logger.info("cleared outputs: %s", out_base_dir)
            except Exception as e:
                logger.warning("failed to clear outputs at %s: %s", out_base_dir, str(e))
        _ensure_dir(masked_dir)
        _ensure_dir(score_dir)

        try:
            images = [f for f in os.listdir(raw_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
            images.sort()
        except Exception:
            images = []

        # 若需要，进行等间距降采样至 max_images_per_object 张
        if isinstance(max_images_per_object, int) and max_images_per_object > 0 and len(images) > max_images_per_object:
            n = len(images)
            k = int(max_images_per_object)
            try:
                idxs = np.linspace(0, n - 1, num=k, dtype=int).tolist()
            except Exception:
                step = (n - 1) / float(k - 1) if k > 1 else 0.0
                idxs = [int(round(i * step)) for i in range(k)]
            seen = set()
            sampled: List[str] = []
            for idx in idxs:
                if idx < 0:
                    idx = 0
                if idx >= n:
                    idx = n - 1
                if idx not in seen:
                    sampled.append(images[idx])
                    seen.add(idx)
            images = sampled

        # 批量评估，保持顺序
        batch_images: List[str] = []
        batch_masks: List[str] = []
        processed_count: int = 0
        for img_name in images:
            stem = os.path.splitext(img_name)[0]
            img_path = os.path.join(raw_dir, img_name)
            mask_path = os.path.join(mask_dir, stem + ".png")
            if not os.path.exists(mask_path):
                logger.warning("mask not found for image: %s", img_path)
                continue
            batch_images.append(img_path)
            batch_masks.append(mask_path)
            if len(batch_images) == 10:
                processed_count += _evaluate_batch(
                    image_paths=batch_images,
                    mask_paths=batch_masks,
                    masked_dir=masked_dir,
                    score_dir=score_dir,
                    prompt=prompt_text,
                    device=device,
                )
                batch_images = []
                batch_masks = []
        if len(batch_images) > 0:
            processed_count += _evaluate_batch(
                image_paths=batch_images,
                mask_paths=batch_masks,
                masked_dir=masked_dir,
                score_dir=score_dir,
                prompt=prompt_text,
                device=device,
            )

        logger.info(
            "object done: %s outputs=%d out_dir=%s",
            obj_dir, processed_count, out_base_dir,
        )
