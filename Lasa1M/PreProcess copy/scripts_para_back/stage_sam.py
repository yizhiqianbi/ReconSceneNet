# -*- coding: utf-8 -*-
import os
import sys
import json
from typing import Dict, Any, List, Optional

import numpy as np
import cv2
import torch

from utils import ensure_dir
from utils import get_logger

# 引入 SAM2 预测器
REPO_ROOT = "/root/autodl-tmp/hubin/ml-cubifyanything"
TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
if TOOLS_DIR not in sys.path:
    sys.path.append(TOOLS_DIR)

from sam2.build_sam import build_sam2_video_predictor  # type: ignore


def _sorted_frames(video_dir: str):
    fs = [f for f in os.listdir(video_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    fs.sort()
    return fs


def _iou_xyxy(a, b):
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    union = max(1e-6, (ax1-ax0)*(ay1-ay0) + (bx1-bx0)*(by1-by0) - inter)
    return inter / union


def _valid_region_from_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return (img_bgr.mean(axis=2) > 1)


def run_sam_for_object(obj_dir: str, out_dir_name: str = "d_818_geo_fused_masks",
                       device: str = "cuda", model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                       ckpt_path: str = "/root/autodl-tmp/hubin/ml-cubifyanything/tools/sam2/checkpoints/sam2.1_hiera_large.pt",
                       apply_roi: bool = True) -> bool:
    logger = get_logger("stage_sam")
    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        logger.warning("skip, missing info.json", extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
        return False

    with open(info_path, "r") as f:
        info_list = json.load(f)

    # 图像目录优先 raw_jpg，否则用 wide 并事先导出 jpg
    rgb_dir = os.path.join(obj_dir, "raw_jpg")
    if not os.path.isdir(rgb_dir):
        rgb_dir = os.path.join(obj_dir, "wide")
    frames = _sorted_frames(rgb_dir)
    if len(frames) == 0:
        logger.warning("skip, no frames in %s", rgb_dir, extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
        return False

    predictor = build_sam2_video_predictor(model_cfg, ckpt_path, device=device)
    logger.info("start frames=%d device=%s", len(frames), device, extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
    state = predictor.init_state(video_path=rgb_dir)
    predictor.reset_state(state)

    # 选择目标对象
    # 若有 priors/mask 的第0帧，按 IoU 选择最匹配 box
    prior_dir = os.path.join(obj_dir, "mask")
    target_idx = 0
    if os.path.isdir(prior_dir):
        first = frames[0]
        stem = os.path.splitext(first)[0]
        m0_path = os.path.join(prior_dir, f"{stem}.png")
        if os.path.exists(m0_path):
            m0 = cv2.imread(m0_path, cv2.IMREAD_GRAYSCALE)
            if m0 is not None:
                ys, xs = np.nonzero(m0 > 0)
                if len(xs) > 0:
                    x0, x1 = int(xs.min()), int(xs.max())
                    y0, y1 = int(ys.min()), int(ys.max())
                    target_box = np.array([x0, y0, x1, y1], np.float32)
                    best_iou, best_idx = -1.0, 0
                    for i, rec in enumerate(info_list):
                        box = np.array(rec.get("box_2d_rend", [0, 0, 0, 0]), dtype=np.float32)
                        j = _iou_xyxy(target_box, box)
                        if j > best_iou:
                            best_iou, best_idx = j, i
                    target_idx = best_idx

    rec0 = info_list[target_idx]
    box = np.array(rec0.get("box_2d_rend", [0, 0, 1, 1]), dtype=np.float32)
    logger.info("selected target_idx=%d box=%s", int(target_idx), np.array2string(box, precision=1), extra={"obj": os.path.basename(obj_dir), "stage": "sam"})

    _ = predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=0,
        obj_id=0,
        box=box
    )

    # 传播并保存
    video_segments: Dict[int, Dict[int, np.ndarray]] = {}
    for out_fidx, out_oids, out_logits in predictor.propagate_in_video(state):
        # 构造 ROI（若有 mask，则使用；否则全图）
        H = out_logits[0].shape[-2]
        W = out_logits[0].shape[-1]
        roi = None
        if apply_roi and os.path.isdir(prior_dir):
            f = frames[out_fidx]
            stem = os.path.splitext(f)[0]
            mp = os.path.join(prior_dir, f"{stem}.png")
            mm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if mm is not None:
                roi = (mm > 0)
        if roi is None:
            roi = np.ones((H, W), dtype=bool)

        for k, oid in enumerate(out_oids):
            if oid != 0:
                continue
            logits = out_logits[k]
            if logits.ndim == 3:
                logits = logits.squeeze(0)
            # ROI 外减小 logits
            logits = logits.clone()
            roi_t = torch.from_numpy(roi).to(logits.device, dtype=torch.bool)
            logits[~roi_t] -= 10.0
            mask = (logits > 0).detach().cpu().numpy().astype(bool)
            video_segments.setdefault(out_fidx, {})[0] = mask
        if out_fidx % 20 == 0:
            logger.info("propagate fidx=%d/%d", int(out_fidx), int(len(frames)), extra={"obj": os.path.basename(obj_dir), "stage": "sam"})

    out_dir = os.path.join(obj_dir, out_dir_name)
    ensure_dir(out_dir)
    for fidx, d in video_segments.items():
        if 0 not in d:
            continue
        fname = os.path.splitext(frames[fidx])[0] + ".png"
        cv2.imwrite(os.path.join(out_dir, fname), (d[0].astype(np.uint8) * 255))

    logger.info("done out_dir=%s", out_dir, extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
    return True


