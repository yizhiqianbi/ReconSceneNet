from __future__ import annotations

import os
import json
from typing import Dict, List, Optional, Tuple
import time
from collections import deque

import numpy as np
from PIL import Image

from pipeline_utils import get_logger

# Optional VLM dependencies (lazy import inside functions)
_VLM: Dict[str, Optional[object]] = {
    "model": None,
    "processor": None,
    "model_id": None,
}


def _load_vlm(model_id: str, device: str = "cuda") -> None:
    """Load Qwen VLM once in this process."""
    if _VLM["model"] is not None and _VLM["model_id"] == model_id:
        return
    logger = get_logger("stage_to_inpaint")
    logger.info("[VLM] Loading model: %s device=%s", model_id, device)
    from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor  # type: ignore
    _VLM["model"] = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype="auto", device_map="auto"
    )
    _VLM["processor"] = AutoProcessor.from_pretrained(model_id)
    _VLM["model_id"] = model_id
    logger.info("[VLM] Loaded: %s", type(_VLM["model"]).__name__)


def _vlm_prompt_basic() -> str:
    return (
        """
你将看到两张图像：
- 图像#1：原始图（raw）
- 图像#2：分割后的 masked 图（前景保留、背景为黑或透明）。

任务：判断该视图是否需要补全（分两类：遮挡型 occlusion、超出边界型 out_of_bounds）。
说明：
- occlusion：目标被其他物体遮挡、内部缺失但未触及图像边界；
- out_of_bounds：目标被画面裁切，前景触达图像边界导致缺失。
- occlusion_by：被遮挡的物体有哪些，以描述列表给出。
- tag：物体的描述，包括物体名称

请仅输出 JSON：
{
  "needs_completion": boolean,
  "type": null | "occlusion" | "out_of_bounds",
  "reason": string, 
  "tag" : string,
  "occlusion_by": list[str],
}
仅返回 JSON，不要额外解释。
"""
    ).strip()


def _vlm_classify_pair(
    raw_path: str,
    masked_path: str,
    model_id: str,
    device: str = "cuda",
    prompt_text: Optional[str] = None,
) -> Optional[Dict]:
    """Run VLM on a pair (raw, masked-colored) and return JSON dict or None on failure.

    Aligns preprocessing and device moves with stage_vlm to ensure GPU execution.
    """
    # Verify inputs exist first
    if not os.path.isfile(raw_path) or not os.path.isfile(masked_path):
        return {
            "needs_completion": False,
            "type": None,
            "reason": "skipped: missing_input_files",
            "tag": "",
            "occlusion_by": [],
        }

    logger = get_logger("stage_to_inpaint")
    try:
        _load_vlm(model_id, device)
        from qwen_vl_utils import process_vision_info  # type: ignore
        import torch  # defer import to worker

        model = _VLM["model"]
        processor = _VLM["processor"]
        if model is None or processor is None:
            return {
                "needs_completion": False,
                "type": None,
                "reason": "skipped: vlm_not_loaded",
                "tag": "",
                "occlusion_by": [],
            }

        prompt = prompt_text or _vlm_prompt_basic()
        logger.info(
            "[VLM] Classify pair start model=%s device=%s raw=%s masked=%s",
            str(model_id), str(device), os.path.basename(raw_path), os.path.basename(masked_path)
        )
        t0 = time.time()
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": raw_path},
                {"type": "image", "image": masked_path},
                {"type": "text", "text": prompt},
            ],
        }]

        text_ctx = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text_ctx],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )

        if device.startswith("cuda") and torch.cuda.is_available():
            inputs = {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in inputs.items()}

        gen_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
        )
        in_ids = inputs["input_ids"][0]
        out_ids = gen_ids[0]
        trimmed = out_ids[len(in_ids):]
        output_text = processor.batch_decode([trimmed], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        dt = time.time() - t0
        if torch.cuda.is_available():
            try:
                alloc = torch.cuda.memory_allocated()
                reserv = torch.cuda.memory_reserved()
                logger.info(
                    "[VLM] Classify pair done in %.2fs | cuda mem alloc=%.2f MB reserved=%.2f MB",
                    dt, alloc/1024/1024, reserv/1024/1024
                )
            except Exception:
                logger.info("[VLM] Classify pair done in %.2fs", dt)
        else:
            logger.info("[VLM] Classify pair done in %.2fs (CPU)", dt)

        # try parse json
        import json as _json
        s = output_text
        b = s.find("{")
        e = s.rfind("}")
        if b >= 0 and e > b:
            s = s[b : e + 1]
        parsed = _json.loads(s)
        # 归一化为与提示一致的 schema
        t = parsed.get("type")
        if isinstance(t, str):
            t = t.strip().lower()
            if t not in ("occlusion", "out_of_bounds"):
                t = None
        return {
            "needs_completion": bool(parsed.get("needs_completion", False)),
            "type": t,
            "reason": parsed.get("reason"),
            "tag": parsed.get("tag") or "",
            "occlusion_by": parsed.get("occlusion_by") if isinstance(parsed.get("occlusion_by"), list) else [],
        }
    except Exception as e:
        # Never propagate — return diagnostic dict so caller records non-null VLM info
        try:
            reason = f"error: {type(e).__name__}: {str(e)[:200]}"
        except Exception:
            reason = "error: vlm_exception"
        logger.warning("[VLM] classify exception: %s", reason)
        return {
            "needs_completion": False,
            "type": None,
            "reason": reason,
            "tag": "",
            "occlusion_by": [],
        }


def _read_image_mask(img_path: str, threshold: int = 10) -> np.ndarray:
    """
    Build a boolean foreground mask from an image that has background removed.
    If RGBA is present, use alpha channel; otherwise, use RGB sum > threshold.
    Returns a boolean array of shape (H, W).
    """
    img = Image.open(img_path)
    if img.mode == "RGBA":
        arr = np.array(img)
        alpha = arr[:, :, 3]
        return alpha > 0
    else:
        img_rgb = img.convert("RGB")
        arr = np.array(img_rgb)
        return arr.sum(axis=2) > threshold


def _border_contact(mask: np.ndarray) -> int:
    """Return number of foreground pixels touching any image border."""
    if mask.size == 0:
        return 0
    h, w = mask.shape
    top = mask[0, :].sum()
    bottom = mask[-1, :].sum()
    left = mask[:, 0].sum()
    right = mask[:, -1].sum()
    return int(top + bottom + left + right)


def _bbox(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return bounding box (y0, x0, y1, x1) of True pixels or None if empty."""
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return int(ys.min()), int(xs.min()), int(ys.max()), int(xs.max())


def _binary_fill_holes(mask: np.ndarray) -> np.ndarray:
    """
    Binary fill holes without external dependencies.
    Algorithm: flood fill the background from image borders; holes are the
    background pixels not reached by flood fill. Return: mask with holes filled.
    """
    h, w = mask.shape
    bg = ~mask
    visited = np.zeros_like(bg, dtype=bool)
    q: deque[Tuple[int, int]] = deque()

    # Seed queue with all border background pixels
    for x in range(w):
        if bg[0, x]:
            q.append((0, x))
        if bg[h - 1, x]:
            q.append((h - 1, x))
    for y in range(h):
        if bg[y, 0]:
            q.append((y, 0))
        if bg[y, w - 1]:
            q.append((y, w - 1))

    # BFS flood fill
    while q:
        y, x = q.popleft()
        if visited[y, x]:
            continue
        visited[y, x] = True
        # 4-neighbors
        if y > 0 and bg[y - 1, x] and not visited[y - 1, x]:
            q.append((y - 1, x))
        if y < h - 1 and bg[y + 1, x] and not visited[y + 1, x]:
            q.append((y + 1, x))
        if x > 0 and bg[y, x - 1] and not visited[y, x - 1]:
            q.append((y, x - 1))
        if x < w - 1 and bg[y, x + 1] and not visited[y, x + 1]:
            q.append((y, x + 1))

    # Holes = background not reached by flood fill
    holes = bg & (~visited)
    return mask | holes


def _classify_mask(mask: np.ndarray, edge_threshold: int = 1, occl_fill_ratio_thr: float = 0.65) -> Tuple[bool, Optional[str], Dict[str, float]]:
    """
    Heuristic classification whether the object needs completion and the type.
    - out_of_bounds: any foreground touching image border (border contact > edge_threshold)
    - occlusion: if not out_of_bounds, but the foreground sparsely fills its bbox
                 or contains interior holes after fill-holes check.

    Returns: (needs_completion, type or None, metrics)
    """
    metrics: Dict[str, float] = {}

    h, w = mask.shape
    fg_area = int(mask.sum())
    metrics["fg_area"] = float(fg_area)
    metrics["image_area"] = float(h * w)

    border_pixels = _border_contact(mask)
    metrics["border_pixels"] = float(border_pixels)

    if border_pixels >= edge_threshold:
        return True, "out_of_bounds", metrics

    bbox = _bbox(mask)
    if bbox is None:
        # empty mask -> nothing to complete
        return False, None, metrics

    y0, x0, y1, x1 = bbox
    # include bbox pixels
    bbox_h = max(1, y1 - y0 + 1)
    bbox_w = max(1, x1 - x0 + 1)
    bbox_area = bbox_h * bbox_w
    bbox_fg = int(mask[y0 : y1 + 1, x0 : x1 + 1].sum())
    bbox_fill_ratio = bbox_fg / float(bbox_area)
    metrics["bbox_area"] = float(bbox_area)
    metrics["bbox_fg_area"] = float(bbox_fg)
    metrics["bbox_fill_ratio"] = float(bbox_fill_ratio)

    # Fast path: if bbox fill ratio already indicates occlusion, skip hole-filling BFS
    if bbox_fill_ratio <= occl_fill_ratio_thr:
        return True, "occlusion", metrics

    # Check holes (background enclosed by FG); if present, likely occlusion
    filled = _binary_fill_holes(mask)
    holes_area = int(filled.sum() - mask.sum())
    metrics["holes_area"] = float(holes_area)
    metrics["holes_ratio_vs_fg"] = float(holes_area) / float(max(1, fg_area))

    # Heuristics for occlusion:
    # - holes present and significant
    if holes_area > 0 and metrics["holes_ratio_vs_fg"] >= 0.02:
        return True, "occlusion", metrics

    return False, None, metrics


def _match_raw_image(raw_dir: str, stem: str) -> Optional[str]:
    """Find raw image file by stem (basename without extension) under raw_dir."""
    for ext in (".jpg", ".jpeg", ".png"):
        cand = os.path.join(raw_dir, stem + ext)
        if os.path.isfile(cand):
            return cand
    return None


def classify_object_and_copy(
    obj_dir: str,
    out_root: str,
    mask_source: str = "sam_mask_sam2",
    edge_threshold: int = 1,
    occl_fill_ratio_thr: float = 0.65,
    copy_raw: bool = True,
    copy_all_for_vlm: bool = True,
    vlm_enable: bool = False,
    vlm_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    vlm_device: str = "cuda",
    vlm_prompt_file: Optional[str] = None,
) -> List[Dict]:
    # 
    copy_raw = True
    copy_all_for_vlm = True
    vlm_enable = True
    vlm_model_id = "Qwen/Qwen2.5-VL-7B-Instruct"
    vlm_device = "cuda"
    vlm_prompt_file = None
    
    """
    For an object directory, classify masked images under masked_image/<mask_source>
    and copy those needing completion into out_root preserving
    train_scenes/<scene_id>/<obj_id>/ structure, including masked and raw_jpg.

    Returns a list of JSON-serializable records for the object.
    """
    logger = get_logger("stage_to_inpaint")

    # Expect obj_dir = .../train_scenes/<scene>/<objid>
    parts = obj_dir.strip(os.sep).split(os.sep)
    if len(parts) < 2:
        logger.warning("bad obj_dir: %s", obj_dir)
        return []
    obj_id = parts[-1]
    scene_id = parts[-2]

    masked_dir = os.path.join(obj_dir, "masked_image", mask_source)
    raw_dir = os.path.join(obj_dir, "raw_jpg")
    if not os.path.isdir(masked_dir):
        return []

    out_root = os.path.expanduser(out_root)
    os.makedirs(out_root, exist_ok=True)
    out_obj_dir = os.path.join(out_root, "train_scenes", scene_id, obj_id)
    out_masked_dir = os.path.join(out_obj_dir, "masked_image", mask_source)
    out_raw_dir = os.path.join(out_obj_dir, "raw_jpg")
    os.makedirs(out_masked_dir, exist_ok=True)
    if copy_raw:
        os.makedirs(out_raw_dir, exist_ok=True)

    items: List[Dict] = []
    names = [n for n in os.listdir(masked_dir) if n.lower().endswith((".png", ".jpg", ".jpeg"))]
    names.sort()
    # Load VLM prompt if provided
    prompt_text = None
    if vlm_enable and vlm_prompt_file and os.path.isfile(os.path.expanduser(vlm_prompt_file)):
        try:
            with open(os.path.expanduser(vlm_prompt_file), "r", encoding="utf-8") as f:
                prompt_text = f.read()
            logger.info("[VLM] Loaded custom prompt from %s", vlm_prompt_file)
        except Exception:
            prompt_text = None
    if vlm_enable:
        logger.info("[VLM] Enabled for object scene=%s obj=%s model=%s device=%s images=%d", scene_id, obj_id, vlm_model_id, vlm_device, len(names))
    else:
        logger.info("[VLM] Disabled for object scene=%s obj=%s images=%d", scene_id, obj_id, len(names))
    for name in names:
        src_img = os.path.join(masked_dir, name)
        stem, _ = os.path.splitext(name)
        mask = _read_image_mask(src_img)
        # heuristic metrics (for record)
        needs_h, cls_h, metrics = _classify_mask(mask, edge_threshold=edge_threshold, occl_fill_ratio_thr=occl_fill_ratio_thr)

        raw_img: Optional[str] = _match_raw_image(raw_dir, stem) if os.path.isdir(raw_dir) else None
        out_img: Optional[str] = None
        out_raw_img: Optional[str] = None

        # Copy all pairs if requested (recommended for VLM judgement)
        if copy_all_for_vlm or (needs_h and cls_h is not None):
            try:
                data = open(src_img, "rb").read()
                out_img = os.path.join(out_masked_dir, name)
                with open(out_img, "wb") as f:
                    f.write(data)
                if copy_raw and raw_img and os.path.isfile(raw_img):
                    rdata = open(raw_img, "rb").read()
                    out_raw_img = os.path.join(out_raw_dir, os.path.basename(raw_img))
                    with open(out_raw_img, "wb") as f:
                        f.write(rdata)
            except Exception as e:
                logger.warning("copy failed %s: %s", src_img, str(e))

        # VLM decision (raw + masked-colored image)
        vlm_json: Optional[Dict] = None
        if vlm_enable:
            if raw_img and os.path.isfile(raw_img):
                vlm_json = _vlm_classify_pair(raw_img, src_img, vlm_model_id, vlm_device, prompt_text)
                # _vlm_classify_pair 已保证 schema 一致；若非 dict，转为错误原因
                if not isinstance(vlm_json, dict):
                    vlm_json = {
                        "needs_completion": False,
                        "type": None,
                        "reason": str(vlm_json),
                        "tag": "",
                        "occlusion_by": [],
                    }
                logger.info(
                    "[VLM] Result for %s: %s",
                    os.path.basename(src_img),
                    json.dumps(vlm_json, ensure_ascii=False)
                )
            else:
                # 明确跳过原因，保持与 prompt 一致的字段
                vlm_json = {
                    "needs_completion": False,
                    "type": None,
                    "reason": "skipped: raw_image_not_found",
                    "tag": "",
                    "occlusion_by": [],
                }
                logger.info("[VLM] Skip for %s: %s", os.path.basename(src_img), vlm_json["reason"]) 

        rec = {
            "scene_id": scene_id,
            "obj_id": obj_id,
            "masked_dir": masked_dir,
            "raw_dir": raw_dir if os.path.isdir(raw_dir) else None,
            "image": src_img,
            "raw_image": raw_img,
            "needs_completion": bool(needs_h),
            "type": cls_h,
            "metrics": metrics,
            "copied_masked_to": out_img,
            "copied_raw_to": out_raw_img,
            "vlm": vlm_json,
        }
        items.append(rec)

    return items


def run_to_inpaint_for_scene(
    scene_dir: str,
    out_root: str,
    mask_source: str = "sam_mask_sam2",
    edge_threshold: int = 1,
    occl_fill_ratio_thr: float = 0.65,
    copy_raw: bool = True,
    copy_all_for_vlm: bool = True,
    vlm_enable: bool = False,
    vlm_model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    vlm_device: str = "cuda",
    vlm_prompt_file: Optional[str] = None,
) -> None:
    """Process all objects within a scene and emit a per-scene JSON index under out_root/index."""
    logger = get_logger("stage_to_inpaint")
    logger.info("to_inpaint scene start: %s", scene_dir)

    # Discover object dirs: dirs containing masked_image/<mask_source>
    is_obj_dir = os.path.isdir(os.path.join(scene_dir, "masked_image", mask_source))
    if is_obj_dir:
        obj_dirs = [scene_dir]
        scene_root = os.path.dirname(scene_dir)
    else:
        scene_root = scene_dir
        obj_dirs = []
        for name in sorted(os.listdir(scene_root)):
            p = os.path.join(scene_root, name)
            if os.path.isdir(os.path.join(p, "masked_image", mask_source)):
                obj_dirs.append(p)

    out_scene = []
    # Copy scene-level instances.json if present
    try:
        scene_id = os.path.basename(scene_root.rstrip(os.sep))
        src_instances = os.path.join(scene_root, "instances.json")
        if os.path.isfile(src_instances):
            out_instances = os.path.join(os.path.expanduser(out_root), "train_scenes", scene_id, "instances.json")
            os.makedirs(os.path.dirname(out_instances), exist_ok=True)
            data = open(src_instances, "rb").read()
            with open(out_instances, "wb") as f:
                f.write(data)
    except Exception:
        pass

    for obj_dir in obj_dirs:
        # Copy object-level info.json if present
        try:
            parts = obj_dir.strip(os.sep).split(os.sep)
            obj_id = parts[-1]
            scene_id2 = parts[-2] if len(parts) >= 2 else scene_id
            src_info = os.path.join(obj_dir, "info.json")
            if os.path.isfile(src_info):
                out_info = os.path.join(os.path.expanduser(out_root), "train_scenes", scene_id2, obj_id, "info.json")
                os.makedirs(os.path.dirname(out_info), exist_ok=True)
                data = open(src_info, "rb").read()
                with open(out_info, "wb") as f:
                    f.write(data)
        except Exception:
            pass

        out_scene.extend(
            classify_object_and_copy(
                obj_dir,
                out_root=out_root,
                mask_source=mask_source,
                edge_threshold=edge_threshold,
                occl_fill_ratio_thr=occl_fill_ratio_thr,
                copy_raw=copy_raw,
                copy_all_for_vlm=copy_all_for_vlm,
                vlm_enable=vlm_enable,
                vlm_model_id=vlm_model_id,
                vlm_device=vlm_device,
                vlm_prompt_file=vlm_prompt_file,
            )
        )

    # Write per-scene index JSON
    parts = scene_root.strip(os.sep).split(os.sep)
    scene_id = parts[-1]
    out_root = os.path.expanduser(out_root)
    index_dir = os.path.join(out_root, "index")
    os.makedirs(index_dir, exist_ok=True)
    out_json = os.path.join(index_dir, f"scene_{scene_id}.json")
    try:
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump({"scene": scene_id, "items": out_scene}, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning("write index failed: %s", str(e))
