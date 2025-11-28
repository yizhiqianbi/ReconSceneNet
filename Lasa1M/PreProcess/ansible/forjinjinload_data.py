import json
import os
from typing import Dict, List, Tuple

import numpy as np


def _to_homogeneous(rt: np.ndarray) -> np.ndarray:
    """Ensure extrinsics are 4x4 by adding the homogeneous row when needed."""
    rt = np.asarray(rt, dtype=np.float32)
    if rt.shape == (4, 4):
        return rt
    if rt.shape == (3, 4):
        bottom = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        return np.vstack((rt, bottom))
    raise ValueError(f"Unsupported RT shape {rt.shape}; expected 3x4 or 4x4")



def get_K_RT_for_timestamp(time_stamp, obj_dir, info_list):
    info = next((item for item in info_list if str(item['timestamp']) == str(time_stamp)), None)
    if info is None:
        return None
    return info["gt_depth_K"], info["gt_RT"]



def load_data(scene_dir: str, obj_id: str):
    obj_path = os.path.join(scene_dir, obj_id)
    masked_img_path = os.path.join(obj_path, "masked_image", "sam_mask_sam2")

    masked_img_paths: List[int] = []
    if os.path.isdir(masked_img_path):
        masked_img_ids = os.listdir(masked_img_path)
        masked_img_paths = [
            int(os.path.splitext(mid)[0])
            for mid in masked_img_ids
            if mid.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
    # masked_img_paths.sort()

    glb_path = os.path.join(obj_path, "output", "sample.glb")
    ply_path = os.path.join(obj_path, "output", "sample.ply")

    pcd_path = os.path.join(obj_path, "pcds", f"{obj_id}.pcd")

    info_path = os.path.join(obj_path, "info.json")

    with open(info_path, 'r') as f:
        info_list = json.load(f)

    intrinsics = []
    extrinsics = []
    for time_stamp in masked_img_paths:
        intrinsic, extrinsic = get_K_RT_for_timestamp(time_stamp, obj_path, info_list)
        intrinsics.append(intrinsic)
        extrinsics.append(extrinsic)
    


    return masked_img_paths, glb_path, ply_path, pcd_path, intrinsics, extrinsics


masked_img_paths, glb_path, ply_path, pcd_path, intrinsics, extrinsics = load_data("/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444503","c2dc854d-4da3-4008-82f5-4ccbcc5fa489")
# test exist

# print(os.path.exists(glb_path))
# print(intrinsics)