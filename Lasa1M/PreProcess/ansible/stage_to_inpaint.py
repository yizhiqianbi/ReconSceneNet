from __future__ import annotations

import os
import json
from typing import Any, Dict, List, Optional, Tuple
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

_CLEARED_INDEX_ROOTS: set[str] = set()

def _try_parse_json(text: Any) -> Optional[Dict[str, Any]]:
    """Trim to the outermost braces and attempt JSON decoding, matching API helper behaviour."""
    if not isinstance(text, str):
        return None
    snippet = text.strip()
    if not snippet:
        return None

    start = snippet.find("{")
    if start == -1:
        return None
    snippet = snippet[start:]
    end = snippet.rfind("}")
    if end != -1:
        snippet = snippet[: end + 1]

    seen: set[str] = set()
    current = snippet
    while current:
        if current in seen:
            break
        seen.add(current)
        try:
            parsed = json.loads(current)
        except json.JSONDecodeError as exc:  # type: ignore[attr-defined]
            cut = max(0, min(exc.pos, len(current)))
            new_current = current[:cut].rstrip()
            if len(new_current) == len(current) and new_current:
                new_current = new_current[:-1].rstrip()
            if not new_current:
                break
            if new_current.endswith(","):
                new_current = new_current[:-1].rstrip()
            if not new_current:
                break
            balance_curly = new_current.count("{") - new_current.count("}")
            balance_square = new_current.count("[") - new_current.count("]")
            if balance_curly < 0 or balance_square < 0:
                break
            current = new_current + ("}" * balance_curly) + ("]" * balance_square)
            continue
        except Exception:
            break
        if isinstance(parsed, dict):
            return parsed
        return None
    return None


def _load_vlm(model_id: str, device: str = "cuda") -> None:
    """Load Qwen VLM once in this process."""
    if _VLM["model"] is not None and _VLM["model_id"] == model_id:
        return
    logger = get_logger("stage_to_inpaint")
    logger.info("[VLM] Loading model: %s device=%s", model_id, device)
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor  # type: ignore

    _VLM["model"] = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id,
        torch_dtype="auto",
        device_map="auto",
    )
    _VLM["processor"] = AutoProcessor.from_pretrained(model_id)
    _VLM["model_id"] = model_id
    logger.info("[VLM] Loaded: %s", type(_VLM["model"]).__name__)


def _vlm_prompt_basic() -> str:
    return (
        """
You will receive two aligned inputs for the same view:
- Image #1: original (raw)
- Image #2: segmented (masked) — foreground kept; background is black or transparent.

Goal: Determine if the mask requires completion and classify the primary cause.

Key definitions (decide using Image #2 boundaries and content consistency with Image #1):
- occlusion: Foreground is internally missing due to other objects blocking it. The masked foreground does NOT have to touch the frame edge. Look for contours interrupted by non-target objects, overlapping edges, or target parts hidden behind other items.
- out_of_bounds: Foreground is truncated by the image frame (touches/bleeds to any image edge) implying missing content outside the field of view.

Tie-breaking:
- If both occlusion and out_of_bounds exist, set "type" to the cause that removes more of the target’s area. Record evidence for both in their respective fields.
- If uncertainty is high, favor occlusion only if there is a visible blocking object; otherwise prefer out_of_bounds.

Naming:
- tag: a single noun (lowercase, singular where possible), e.g., "mug", "bicycle".
- caption: 1 short sentence describing the target (appearance, pose, attributes), no background details.

What to extract:
- occlusion_by: list of occluding objects with optional position/size notes (e.g., "hand (top-right, small)", "tree branch (center, thin)").
- occlusion_descrip: list of how/where the target is blocked (e.g., "rim covered by hand", "left wheel hidden by curb").
- out_of_bounds flag and out_of_bounds_descrip: indicate edges touched and what parts are missing (e.g., "cropped at left and top; handle outside frame").

Constraints and formatting:
- Output JSON only (no prose). Follow the exact schema below.
- reason: ≤140 characters; state why completion is needed or why not.
- If needs_completion=false, set type=null and leave occlusion_by/occlusion_descrip empty; set out_of_bounds=false and out_of_bounds_descrip="".
- Avoid guesses for object names; use generic terms if unsure (e.g., "box", "person").

Schema (output exactly this structure):
{
  "needs_completion": boolean,
  "type": null | "occlusion" | "out_of_bounds",
  "reason": string,
  "tag": string,
  "caption": string,
  "occlusion_by": list[string],
  "occlusion_descrip": list[string],
  "out_of_bounds": boolean,
  "out_of_bounds_descrip": string,
  "boundary_touch_sides": list["left" | "right" | "top" | "bottom"],
  "confidence": number
}

Population rules for added fields:
- boundary_touch_sides: list all frame edges where the foreground mask touches.
- confidence: 0.0–1.0 reflecting certainty of the overall judgment.

"""
    ).strip()


def _vlm_classify_pair(
    raw_path: str,
    masked_path: str,
    model_id: str,
    device: str = "cuda",
    prompt_text: Optional[str] = None,
) -> Dict[str, Any]:
    """Run VLM locally on a pair (raw, masked-colored) and mirror the API helper response shape."""
    logger = get_logger("stage_to_inpaint")

    if not os.path.isfile(raw_path) or not os.path.isfile(masked_path):
        missing_parts: List[str] = []
        if not os.path.isfile(raw_path):
            missing_parts.append("raw")
        if not os.path.isfile(masked_path):
            missing_parts.append("masked")
        if missing_parts:
            return {"error": f"missing_input_files:{','.join(missing_parts)}"}
        return {"error": "missing_input_files"}

    try:
        _load_vlm(model_id, device)
        import torch  # defer import to worker

        model = _VLM["model"]
        processor = _VLM["processor"]
        if model is None or processor is None:
            return {"error": "vlm_not_loaded"}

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

        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

        model_device = getattr(model, "device", None)
        if model_device is None:
            try:
                model_device = next(model.parameters()).device
            except StopIteration:
                model_device = torch.device("cpu")
        if isinstance(model_device, str):
            model_device = torch.device(model_device)
        inputs = inputs.to(model_device)

        gen_ids = model.generate(
            **inputs,
            max_new_tokens=320,
            do_sample=False,
            temperature=0.0,
            top_p=1.0,
            num_beams=1,
        )
        in_ids = inputs["input_ids"][0]
        out_ids = gen_ids[0]
        trimmed = out_ids[len(in_ids):]
        output_text = processor.batch_decode(
            [trimmed], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        dt = time.time() - t0
        if (
            isinstance(model_device, torch.device)
            and model_device.type == "cuda"
            and torch.cuda.is_available()
        ):
            try:
                logger.info(
                    "[VLM] Classify pair done in %.2fs | cuda mem alloc=%.2f MB reserved=%.2f MB",
                    dt,
                    torch.cuda.memory_allocated(model_device) / 1024 / 1024,
                    torch.cuda.memory_reserved(model_device) / 1024 / 1024,
                )
            except Exception:
                logger.info("[VLM] Classify pair done in %.2fs", dt)
        else:
            logger.info("[VLM] Classify pair done in %.2fs (device=%s)", dt, model_device)

        result: Dict[str, Any] = {"text": output_text}
        parsed = _try_parse_json(output_text)
        if parsed is not None:
            result["json"] = parsed
        else:
            logger.warning(
                "[VLM] JSON parse failed for %s",
                os.path.basename(masked_path),
            )
            logger.debug("[VLM] raw output text: %s", output_text)
        return result
    except Exception as e:
        reason = f"{type(e).__name__}: {str(e)}"
        logger.warning("[VLM] classify exception: %s", reason)
        return {"error": reason[:200]}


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


def _boundary_touch_sides(mask: np.ndarray) -> List[str]:
    """Return list of image borders touched by the foreground mask."""
    sides: List[str] = []
    if mask.size == 0:
        return sides
    h, w = mask.shape
    if w > 0 and np.any(mask[:, 0]):
        sides.append("left")
    if w > 1 and np.any(mask[:, w - 1]):
        sides.append("right")
    if h > 0 and np.any(mask[0, :]):
        sides.append("top")
    if h > 1 and np.any(mask[h - 1, :]):
        sides.append("bottom")
    return sides


def _classify_mask(
    mask: np.ndarray,
    edge_threshold: int = 1,
    occl_fill_ratio_thr: float = 0.65,
) -> Tuple[bool, Optional[str], Dict[str, Any]]:
    """
    Heuristic classification whether the object needs completion and the type.
    - out_of_bounds: any foreground touching image border (border contact > edge_threshold)
    - occlusion: if not out_of_bounds, but the foreground sparsely fills its bbox
                 or contains interior holes after fill-holes check.

    Returns: (needs_completion, type or None, metrics)
    """
    metrics: Dict[str, Any] = {}

    h, w = mask.shape
    fg_area = int(mask.sum())
    metrics["fg_area"] = float(fg_area)
    metrics["image_area"] = float(h * w)

    border_pixels = _border_contact(mask)
    metrics["border_pixels"] = float(border_pixels)
    boundary_sides = _boundary_touch_sides(mask)
    metrics["boundary_touch_sides"] = boundary_sides
    metrics["out_of_bounds_heuristic"] = bool(border_pixels >= edge_threshold)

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


def _normalize_model_output(
    vlm_payload: Any,
    needs_completion_heuristic: bool,
    type_heuristic: Optional[str],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Merge VLM response (if any) with heuristic fallbacks so downstream
    consumers receive a consistent schema.
    """
    logger = get_logger("stage_to_inpaint")

    def _as_str_list(value: Any) -> List[str]:
        if isinstance(value, list):
            result = []
            for elem in value:
                if isinstance(elem, str):
                    result.append(elem)
                else:
                    result.append(str(elem))
            return result
        if value is None:
            return []
        return [str(value)]

    def _as_boundary_list(value: Any, fallback: List[str]) -> List[str]:
        allowed_order = ["left", "right", "top", "bottom"]
        source = _as_str_list(value) if value is not None else fallback
        filtered = [side for side in source if side in allowed_order]
        seen = set()
        ordered: List[str] = []
        for side in allowed_order:
            if side in filtered and side not in seen:
                ordered.append(side)
                seen.add(side)
        return ordered

    boundary_sides = _as_boundary_list(metrics.get("boundary_touch_sides"), [])
    vlm_error: Optional[str] = None
    vlm_payload_dict: Optional[Dict[str, Any]] = None

    if isinstance(vlm_payload, dict):
        candidate = vlm_payload.get("model_output")
        if isinstance(candidate, dict):
            vlm_payload_dict = candidate
        else:
            vlm_payload_dict = vlm_payload
        if (
            "error" in vlm_payload_dict
            and not any(key in vlm_payload_dict for key in ("needs_completion", "reason", "caption", "tag"))
        ):
            vlm_error = str(vlm_payload_dict.get("error"))
            vlm_payload_dict = None
    elif isinstance(vlm_payload, str):
        parsed = _try_parse_json(vlm_payload)
        if isinstance(parsed, dict):
            vlm_payload_dict = parsed
        else:
            vlm_error = vlm_payload
    elif vlm_payload is not None:
        parsed = _try_parse_json(str(vlm_payload))
        if isinstance(parsed, dict):
            vlm_payload_dict = parsed
        else:
            vlm_error = str(vlm_payload)

    # Heuristic fallback template
    fallback_reason: str
    fallback_confidence: float
    fallback_out_desc = ""
    fallback_out_flag = False

    if needs_completion_heuristic:
        if type_heuristic == "out_of_bounds":
            fallback_reason = "Mask touches frame boundary; completion likely requires out-of-view content."
            fallback_confidence = 0.35
            fallback_out_flag = True
            if boundary_sides:
                fallback_out_desc = f"Touches edges: {', '.join(boundary_sides)}."
            else:
                fallback_out_desc = "Touches frame boundary."
        elif type_heuristic == "occlusion":
            fallback_reason = "Mask contains interior gaps; object appears occluded."
            fallback_confidence = 0.35
        else:
            fallback_reason = "Heuristic flagged missing content but type is uncertain."
            fallback_confidence = 0.3
    else:
        fallback_reason = "Mask covers object without major boundary contact or gaps."
        fallback_confidence = 0.55
        boundary_sides = []

    if vlm_error:
        truncated_error = vlm_error if len(vlm_error) <= 180 else (vlm_error[:177] + "...")
        logger.warning("[VLM] fallback to heuristic output: %s", truncated_error)
        fallback_reason = f"{fallback_reason} (VLM error: {truncated_error})"

    normalized: Dict[str, Any] = {
        "needs_completion": bool(needs_completion_heuristic),
        "type": type_heuristic if needs_completion_heuristic else None,
        "reason": fallback_reason,
        "tag": "object",
        "caption": "",
        "occlusion_by": [],
        "occlusion_descrip": [],
        "out_of_bounds": fallback_out_flag,
        "out_of_bounds_descrip": fallback_out_desc,
        "boundary_touch_sides": boundary_sides,
        "confidence": float(fallback_confidence),
    }

    if vlm_payload_dict is None:
        return normalized

    # Merge VLM payload on top of fallback defaults.
    payload = dict(vlm_payload_dict)
    if "needs_completion" in payload:
        try:
            normalized["needs_completion"] = bool(payload["needs_completion"])
        except Exception:
            pass
    if normalized["needs_completion"]:
        vlm_type = payload.get("type")
        if vlm_type in ("occlusion", "out_of_bounds", None):
            normalized["type"] = vlm_type
        elif isinstance(vlm_type, str):
            normalized["type"] = vlm_type
    else:
        normalized["type"] = None

    for key in ("reason", "tag", "caption", "out_of_bounds_descrip"):
        if key in payload and payload[key] is not None:
            normalized[key] = str(payload[key])

    if "occlusion_by" in payload:
        normalized["occlusion_by"] = _as_str_list(payload["occlusion_by"])
    if "occlusion_descrip" in payload:
        normalized["occlusion_descrip"] = _as_str_list(payload["occlusion_descrip"])

    if "out_of_bounds" in payload:
        try:
            normalized["out_of_bounds"] = bool(payload["out_of_bounds"])
        except Exception:
            pass
    else:
        normalized["out_of_bounds"] = normalized["type"] == "out_of_bounds"

    normalized["boundary_touch_sides"] = _as_boundary_list(
        payload.get("boundary_touch_sides"),
        normalized["boundary_touch_sides"],
    )

    if "confidence" in payload:
        try:
            confidence_val = float(payload["confidence"])
            # clamp into [0,1]
            confidence_val = max(0.0, min(1.0, confidence_val))
            normalized["confidence"] = confidence_val
        except Exception:
            pass

    # If VLM says no completion, clear occlusion/out-of-bounds specific info.
    if not normalized["needs_completion"]:
        normalized["type"] = None
        normalized["occlusion_by"] = []
        normalized["occlusion_descrip"] = []
        normalized["out_of_bounds"] = False
        normalized["out_of_bounds_descrip"] = ""
        normalized["boundary_touch_sides"] = []

    return normalized


def _match_raw_image(raw_dir: str, stem: str) -> Optional[str]:
    """Find raw image file by stem (basename without extension) under raw_dir."""
    for ext in (".jpg", ".jpeg", ".png"):
        cand = os.path.join(raw_dir, stem + ext)
        if os.path.isfile(cand):
            return cand
    return None


def _clear_index_json(out_root: str) -> None:
    """Remove any existing index JSON files before generating new ones."""
    global _CLEARED_INDEX_ROOTS
    out_root_expanded = os.path.expanduser(out_root)
    if out_root_expanded in _CLEARED_INDEX_ROOTS:
        return
    index_dir = os.path.join(out_root_expanded, "index")
    if not os.path.isdir(index_dir):
        _CLEARED_INDEX_ROOTS.add(out_root_expanded)
        return
    for name in os.listdir(index_dir):
        if name.lower().endswith(".json"):
            path = os.path.join(index_dir, name)
            try:
                os.remove(path)
            except FileNotFoundError:
                continue
            except Exception as exc:
                logger = get_logger("stage_to_inpaint")
                logger.warning("Failed to remove stale index file %s: %s", path, exc)
    _CLEARED_INDEX_ROOTS.add(out_root_expanded)


def classify_object_and_copy(
    obj_dir: str,
    out_root: str,
    mask_source: str = "sam_mask_sam2",
    edge_threshold: int = 1,
    occl_fill_ratio_thr: float = 0.65,
    copy_raw: bool = True,
   copy_all_for_vlm: bool = True,
   vlm_enable: bool = False,
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    vlm_device: str = "cuda",
    vlm_prompt_file: Optional[str] = None,
) -> List[Dict]:
    # 
    copy_raw = True
    copy_all_for_vlm = True
    vlm_enable = True
    vlm_model_id = "Qwen/Qwen3-VL-8B-Instruct"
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
        vlm_payload: Optional[Any] = None
        if vlm_enable:
            if raw_img and os.path.isfile(raw_img):
                vlm_result = _vlm_classify_pair(raw_img, src_img, vlm_model_id, vlm_device, prompt_text)
                if isinstance(vlm_result, dict):
                    if "json" in vlm_result:
                        vlm_payload = vlm_result["json"]
                    else:
                        vlm_payload = vlm_result.get("text") or vlm_result
                else:
                    vlm_payload = {"error": f"unexpected_vlm_result:{type(vlm_result).__name__}"}
                logger.info("[VLM] Result for %s: %s", os.path.basename(src_img), json.dumps(vlm_payload, ensure_ascii=False))
            else:
                vlm_payload = {"error": "raw_image_not_found"}
                logger.info("[VLM] Skip for %s: raw_image_not_found", os.path.basename(src_img))

        record = {
            "scene_id": scene_id,
            "obj_id": obj_id,
            "timestamp": stem,
            "item_id": f"{scene_id}/{obj_id}/{stem}",
            "model_output": _normalize_model_output(
                vlm_payload,
                needs_completion_heuristic=bool(needs_h),
                type_heuristic=cls_h,
                metrics=metrics,
            ),
        }
        items.append(record)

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
    vlm_model_id: str = "Qwen/Qwen3-VL-8B-Instruct",
    vlm_device: str = "cuda",
    vlm_prompt_file: Optional[str] = None,
) -> None:
    """Process all objects within a scene and emit a per-scene JSON index under out_root/index."""
    logger = get_logger("stage_to_inpaint")
    logger.info("to_inpaint scene start: %s", scene_dir)

    # Ensure stale index JSON files do not linger between runs.
    _clear_index_json(out_root)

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
