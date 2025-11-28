from __future__ import annotations

import os
import json
import shutil
from typing import Optional, List, Dict, Any

import cv2
import numpy as np
import torch
from modelscope import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

from pipeline_utils import get_logger


_CACHE: Dict[str, Any] = {
    "model": None,
    "processor": None,
    "model_id": None,
    "device": None,
}


def _ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def _load_model(model_id: str, device: str) -> None:
    logger = get_logger("vlm_fixture")
    if (
        _CACHE["model"] is not None
        and _CACHE["processor"] is not None
        and _CACHE.get("model_id") == model_id
        and _CACHE.get("device") == device
    ):
        return
    logger.info("loading VLM for fixture filter: %s on %s", model_id, device)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, torch_dtype="auto", device_map="auto"
    )
    processor = AutoProcessor.from_pretrained(model_id)
    _CACHE.update({
        "model": model,
        "processor": processor,
        "model_id": model_id,
        "device": device,
    })


def preload_vlm(model_id: str, device: str) -> None:
    _load_model(model_id, device)


def _default_prompt() -> str:
    return (
        """
You are a strict visual inspector for architectural fixtures.
Classify ONLY based on the masked object pixels (background is black).

Definition of FIXTURE (true): permanent, structural elements that cannot be easily moved: walls, floors, ceilings, built-in cabinets, countertops, fixed windows, doors, large tiles, permanent stairs, pillars.
NOT a fixture (false): furniture, lamps/lights, chairs, tables, decorations, appliances, tools, boxes, plants, toys, any movable object.

Output ONLY JSON with the exact fields:
{
  "is_fixture": boolean,
  "label": string,
  "reason": string
}
"""
    ).strip()


def _try_parse_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    if "```" in text:
        parts = text.split("```")
        for part in parts:
            s = part.strip()
            if not s:
                continue
            if "\n" in s:
                first, rest = s.split("\n", 1)
                candidate = rest if first.lower() in ("json", "javascript") else s
            else:
                candidate = s
            try:
                return json.loads(candidate)
            except Exception:
                continue
    l = text.find("{")
    r = text.rfind("}")
    if l != -1 and r != -1 and r > l:
        try:
            return json.loads(text[l : r + 1])
        except Exception:
            return None
    return None


def _classify_fixture(masked_path: str, prompt: str, device: str) -> Dict[str, Any]:
    model = _CACHE["model"]
    processor = _CACHE["processor"]

    messages = [{
        "role": "user",
        "content": [
            {"type": "image", "image": masked_path},
            {"type": "text", "text": prompt},
        ],
    }]
    text_ctx = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text_ctx], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    if device.startswith("cuda") and torch.cuda.is_available():
        inputs = {k: (v.cuda() if hasattr(v, "cuda") else v) for k, v in inputs.items()}

    gen_ids = model.generate(**inputs)
    in_ids = inputs["input_ids"][0]
    out_ids = gen_ids[0]
    trimmed = out_ids[len(in_ids):]
    text = processor.batch_decode([trimmed], skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
    parsed = _try_parse_json(text)
    if parsed is None:
        parsed = {"raw_text": text}
    return parsed


def run_vlm_fixture_for_scene(
    scene_dir: str,
    out_dir_name: str = "vlm_eval",
    device: str = "cuda",
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    prompt_text: Optional[str] = None,
    src_subdir: str = "masked_image",
    dst_subdir: str = "masked_image_nofix",
    max_images_per_object: int = 0,
) -> None:
    """Classify masked images as fixtures vs non-fixtures and copy non-fixture images.

    For each object directory under scene_dir:
      - Read <obj>/<out_dir_name>/<src_subdir>/*.png
      - For each image, run VLM classification with prompt_text (or default)
      - Write per-image tag JSON to <obj>/<out_dir_name>/fixture_tags/<stem>.json
      - If is_fixture is False, copy the masked image to <obj>/<out_dir_name>/<dst_subdir>/
    """
    logger = get_logger("vlm_fixture")
    _CACHE["model_id"] = model_id
    _CACHE["device"] = device
    _load_model(model_id, device)

    if prompt_text is None or len(str(prompt_text).strip()) == 0:
        prompt_text = _default_prompt()

    # Find object dirs under scene
    def find_object_dirs(root: str) -> List[str]:
        dirs: List[str] = []
        try:
            names = sorted(os.listdir(root))
        except Exception:
            return dirs
        for name in names:
            p = os.path.join(root, name)
            if not os.path.isdir(p):
                continue
            if os.path.isdir(os.path.join(p, "raw_jpg")):
                dirs.append(p)
        return dirs

    obj_dirs = find_object_dirs(scene_dir)
    logger.info("fixture filter scene=%s objects=%d", scene_dir, int(len(obj_dirs)))

    for obj_dir in obj_dirs:
        base = os.path.join(obj_dir, out_dir_name)
        src_dir = os.path.join(base, src_subdir)
        if not os.path.isdir(src_dir):
            # nothing to do for this object
            continue
        dst_dir = os.path.join(base, dst_subdir)
        tag_dir = os.path.join(base, "fixture_tags")
        # 清理上次运行结果，保持幂等
        if os.path.isdir(dst_dir):
            try:
                shutil.rmtree(dst_dir)
            except Exception:
                pass
        if os.path.isdir(tag_dir):
            try:
                shutil.rmtree(tag_dir)
            except Exception:
                pass
        _ensure_dir(dst_dir)
        _ensure_dir(tag_dir)

        try:
            imgs = [f for f in os.listdir(src_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
            imgs.sort()
        except Exception:
            imgs = []

        # downsample if needed
        if isinstance(max_images_per_object, int) and max_images_per_object > 0 and len(imgs) > max_images_per_object:
            n = len(imgs)
            k = int(max_images_per_object)
            try:
                idxs = np.linspace(0, n - 1, num=k, dtype=int).tolist()
            except Exception:
                step = (n - 1) / float(k - 1) if k > 1 else 0.0
                idxs = [int(round(i * step)) for i in range(k)]
            seen = set()
            sampled: List[str] = []
            for idx in idxs:
                idx = max(0, min(idx, n - 1))
                if idx not in seen:
                    sampled.append(imgs[idx])
                    seen.add(idx)
            imgs = sampled

        for name in imgs:
            src_path = os.path.join(src_dir, name)
            # Skip fully-black
            img = cv2.imread(src_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            if not np.any(img):
                continue
            stem, _ = os.path.splitext(name)
            try:
                tag = _classify_fixture(src_path, prompt_text, device)
            except Exception as e:
                tag = {"error": str(e)}

            # Persist tag json
            tag_path = os.path.join(tag_dir, stem + ".json")
            with open(tag_path, "w", encoding="utf-8") as f:
                json.dump(tag, f, ensure_ascii=False, indent=2)

            # Decide copy
            is_fixture = False
            if isinstance(tag, dict):
                if "is_fixture" in tag:
                    try:
                        is_fixture = bool(tag["is_fixture"])  # type: ignore[truthy-bool]
                    except Exception:
                        pass
                else:
                    # heuristic: textual fallback
                    raw = str(tag.get("raw_text", "")).lower()
                    if raw:
                        if "true" in raw and any(w in raw for w in ("wall", "floor", "ceiling", "built-in", "permanent", "structural")):
                            is_fixture = True
                        elif "false" in raw or any(w in raw for w in ("lamp", "light", "furniture", "movable", "not fixture")):
                            is_fixture = False

            if not is_fixture:
                try:
                    shutil.copy2(src_path, os.path.join(dst_dir, name))
                except Exception:
                    # fallback to rewrite
                    cv2.imwrite(os.path.join(dst_dir, stem + ".png"), img)


__all__ = [
    "preload_vlm",
    "run_vlm_fixture_for_scene",
]
