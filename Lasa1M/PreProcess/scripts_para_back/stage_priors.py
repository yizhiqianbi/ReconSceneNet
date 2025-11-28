# -*- coding: utf-8 -*-
import os
import json
from typing import Tuple, Optional

import numpy as np
import cv2
import torch
import open3d as o3d

from utils import ensure_dir
from utils import get_logger


def to_homogeneous(RT):
    arr = np.asarray(RT, dtype=np.float32)
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float32)
        out[:3, :] = arr
        return out
    if arr.shape == (4, 4):
        return arr.astype(np.float32)
    raise ValueError("RT shape must be 3x4 or 4x4")


def project_points_world_to_image(points_world: np.ndarray, K: np.ndarray, RT_cam_to_world: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """世界点投影到像素坐标。
    返回 (u, v, z_cam) 均为一维数组，仅保留 z>0 的点。
    """
    # world->camera
    RT_w2c = np.linalg.inv(RT_cam_to_world)
    # 齐次
    n = points_world.shape[0]
    homo = np.concatenate([points_world, np.ones((n, 1), dtype=np.float32)], axis=1)  # (N,4)
    cam = (RT_w2c @ homo.T).T[:, :3]  # (N,3)
    X, Y, Z = cam[:, 0], cam[:, 1], cam[:, 2]
    valid = Z > 1e-6
    X, Y, Z = X[valid], Y[valid], Z[valid]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    u = fx * (X / Z) + cx
    v = fy * (Y / Z) + cy
    return u, v, Z


def draw_mask_from_points(u: np.ndarray, v: np.ndarray, image_shape: Tuple[int, int], radius: int = 2) -> np.ndarray:
    H, W = image_shape
    mask = np.zeros((H, W), dtype=np.uint8)
    u_i = np.round(u).astype(np.int32)
    v_i = np.round(v).astype(np.int32)
    inside = (u_i >= 0) & (u_i < W) & (v_i >= 0) & (v_i < H)
    u_i = u_i[inside]
    v_i = v_i[inside]
    # 逐点绘制小圆
    for uu, vv in zip(u_i, v_i):
        cv2.circle(mask, (uu, vv), radius, 255, -1)
    return mask


def scaled_box(box_xyxy: np.ndarray, scale: float, W: int, H: int) -> np.ndarray:
    x0, y0, x1, y1 = box_xyxy.astype(np.float32)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    w = (x1 - x0) * scale
    h = (y1 - y0) * scale
    x0n, y0n = cx - 0.5 * w, cy - 0.5 * h
    x1n, y1n = cx + 0.5 * w, cy + 0.5 * h
    x0n = max(0, min(W - 1, x0n))
    x1n = max(0, min(W - 1, x1n))
    y0n = max(0, min(H - 1, y0n))
    y1n = max(0, min(H - 1, y1n))
    return np.array([x0n, y0n, x1n, y1n], dtype=np.int32)


def run_priors_for_object(obj_dir: str, obj_id: str, radius_px: int = 2, box_scale: float = 1.0, skip_existing: bool = True) -> bool:
    logger = get_logger("stage_priors")
    pcd_path = os.path.join(obj_dir, "pcds", f"{obj_id}.ply")
    if not os.path.exists(pcd_path):
        logger.warning("skip, no pcd path=%s", pcd_path, extra={"obj": obj_id, "stage": "priors"})
        return False

    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        logger.warning("skip, missing info.json", extra={"obj": obj_id, "stage": "priors"})
        return False

    with open(info_path, "r") as f:
        info_list = json.load(f)

    logger.info("start radius=%d box_scale=%.2f", int(radius_px), float(box_scale), extra={"obj": obj_id, "stage": "priors"})
    pcd = o3d.io.read_point_cloud(pcd_path)
    pts = np.asarray(pcd.points, dtype=np.float32)
    if pts.size == 0:
        logger.warning("empty pcd", extra={"obj": obj_id, "stage": "priors"})
        return False

    wide_dir = os.path.join(obj_dir, "wide")
    out_dir = os.path.join(obj_dir, "mask")
    ensure_dir(out_dir)

    # 按 wide 下的时间戳生成
    for timestamp in os.listdir(wide_dir):
        ts_dir = os.path.join(wide_dir, timestamp)
        if not os.path.isdir(ts_dir):
            continue
        out_path = os.path.join(out_dir, f"{timestamp}.png")
        if skip_existing and os.path.exists(out_path):
            continue

        rgb_path = os.path.join(ts_dir, "image.png")
        img = cv2.imread(rgb_path, cv2.IMREAD_COLOR)
        if img is None:
            continue

        H, W = img.shape[:2]

        # 查找对应 info 记录
        rec = next((r for r in info_list if str(r.get("timestamp")) == str(timestamp)), None)
        if rec is None:
            continue

        K = np.asarray(rec.get("gt_depth_K"), dtype=np.float32)
        RT_c2w = to_homogeneous(rec.get("gt_RT"))

        # 投影
        u, v, z = project_points_world_to_image(pts, K, RT_c2w)
        mask = draw_mask_from_points(u, v, (H, W), radius=radius_px)

        # ROI 裁剪（可选）
        box = np.asarray(rec.get("box_2d_rend"), dtype=np.float32)
        if box.size == 4 and box_scale is not None and box_scale > 0:
            bx0, by0, bx1, by1 = scaled_box(box, box_scale, W, H)
            mask = mask[by0:by1, bx0:bx1]

        ok = cv2.imwrite(out_path, mask)
        if not ok:
            logger.error("save failed path=%s", out_path, extra={"obj": obj_id, "stage": "priors"})

    logger.info("done out_dir=%s", out_dir, extra={"obj": obj_id, "stage": "priors"})
    return True


