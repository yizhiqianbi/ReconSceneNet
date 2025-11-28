import os
from typing import Dict, Any, List, Optional

import numpy as np
import cv2

from pipeline_utils import ensure_dir
from pipeline_utils import get_logger


def _sorted_frames(video_dir: str) -> List[str]:
    fs = [f for f in os.listdir(video_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    fs.sort()
    return fs


def _find_image_for_stem(img_dir: str, stem: str) -> Optional[str]:
    for ext in (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"):
        p = os.path.join(img_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def _apply_mask(img_bgr: np.ndarray, mask_bool: np.ndarray, bg_color=(0, 0, 0)) -> np.ndarray:
    """Apply a hard mask: keep masked pixels, set background to bg_color (default black)."""
    if img_bgr is None or mask_bool is None:
        return img_bgr
    h, w = img_bgr.shape[:2]
    if mask_bool.shape[0] != h or mask_bool.shape[1] != w:
        mask_bool = cv2.resize(mask_bool.astype(np.uint8) * 255, (w, h), interpolation=cv2.INTER_NEAREST) > 127
    out = np.zeros_like(img_bgr)
    if isinstance(bg_color, tuple) and len(bg_color) == 3:
        out[:, :] = np.array(bg_color, dtype=out.dtype)
    out[mask_bool] = img_bgr[mask_bool]
    return out


def run_mask_vis_for_object(obj_dir: str,
                            out_dir_name: str = "masked_image",
                            sources: Optional[List[str]] = None,
                            alpha: float = 0.5) -> bool:
    logger = get_logger("mask_vis")
    if sources is None:
        sources = ["sam_mask", "sam_mask_sam2"]

    # image frames
    rgb_dir = os.path.join(obj_dir, "raw_jpg")
    if not os.path.isdir(rgb_dir):
        rgb_dir = os.path.join(obj_dir, "wide")
    if not os.path.isdir(rgb_dir):
        logger.warning("no rgb directory in %s", obj_dir)
        return False

    # output root
    out_root = os.path.join(obj_dir, out_dir_name)
    ensure_dir(out_root)

    # for each source, create subfolder for clarity
    src_colors = {
        "sam_mask": (0, 255, 0),        # green
        "sam_mask_sam2": (0, 0, 255),   # red
    }

    success_any = False
    for src in sources:
        mask_dir = os.path.join(obj_dir, src)
        if not os.path.isdir(mask_dir):
            continue
        out_dir = os.path.join(out_root, src)
        ensure_dir(out_dir)

        # Iterate masks to avoid full image scan; match stems back to image
        mask_files = [f for f in os.listdir(mask_dir) if f.lower().endswith(".png")]
        mask_files.sort()
        # color kept for potential contour use; not used in hard mask
        for mf in mask_files:
            stem, _ = os.path.splitext(mf)
            img_path = _find_image_for_stem(rgb_dir, stem)
            if img_path is None:
                continue
            img = cv2.imread(img_path, cv2.IMREAD_COLOR)
            if img is None:
                continue
            mk = cv2.imread(os.path.join(mask_dir, mf), cv2.IMREAD_GRAYSCALE)
            if mk is None:
                continue
            mask_bool = mk > 0
            # filter out all-black or all-white masks
            total = mask_bool.size
            nz = int(mask_bool.sum())
            if nz == 0 or nz == total:
                continue
            vis = _apply_mask(img, mask_bool, bg_color=(0, 0, 0))
            cv2.imwrite(os.path.join(out_dir, stem + ".png"), vis)
            success_any = True

    return success_any


def run_mask_vis_for_scene(scene_dir: str,
                           out_dir_name: str = "masked_image",
                           sources: Optional[List[str]] = None,
                           alpha: float = 0.5) -> bool:
    logger = get_logger("mask_vis")
    if not os.path.isdir(scene_dir):
        return False
    try:
        obj_ids = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
        obj_ids.sort()
    except Exception:
        return False
    ok_any = False
    for oid in obj_ids:
        obj_dir = os.path.join(scene_dir, oid)
        try:
            ok = run_mask_vis_for_object(obj_dir, out_dir_name=out_dir_name, sources=sources, alpha=alpha)
            ok_any = ok_any or ok
        except Exception:
            pass
    return ok_any


def run_mask_vis_for_scenes_sharded(scenes_dir: str,
                                    host_index: int,
                                    total_hosts: int,
                                    out_dir_name: str = "masked_image",
                                    sources: Optional[List[str]] = None,
                                    alpha: float = 0.5) -> bool:
    logger = get_logger("mask_vis")
    try:
        all_scenes = [d for d in os.listdir(scenes_dir) if os.path.isdir(os.path.join(scenes_dir, d))]
        all_scenes.sort()
    except Exception:
        return False
    shard = all_scenes[host_index::total_hosts] if total_hosts and total_hosts > 1 else all_scenes
    ok_any = False
    for s in shard:
        ok = run_mask_vis_for_scene(os.path.join(scenes_dir, s), out_dir_name=out_dir_name, sources=sources, alpha=alpha)
        ok_any = ok_any or ok
    return ok_any
