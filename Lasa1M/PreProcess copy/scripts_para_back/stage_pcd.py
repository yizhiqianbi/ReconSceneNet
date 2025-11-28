# -*- coding: utf-8 -*-
import os
import sys
from typing import Optional
import numpy as np
import open3d as o3d
from utils import get_logger

# 允许导入 data/scripts 下的实现
REPO_ROOT = "/root/autodl-tmp/hubin/ml-cubifyanything"
SCRIPTS_DIR = os.path.join(REPO_ROOT, "data", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.append(SCRIPTS_DIR)

try:
    from Preprocess_PCD import build_object_point_cloud, save_point_cloud  # type: ignore
except Exception:
    build_object_point_cloud = None
    save_point_cloud = None


def run_pcd_for_object(obj_dir: str, obj_id: str, max_depth_m: float = 10.0, skip_existing: bool = True) -> bool:
    logger = get_logger("stage_pcd")
    out_dir = os.path.join(obj_dir, "pcds")
    out_path = os.path.join(out_dir, f"{obj_id}.ply")
    if skip_existing and os.path.exists(out_path):
        logger.info("skip exists path=%s", out_path, extra={"obj": obj_id, "stage": "pcd"})
        return True

    if build_object_point_cloud is None:
        logger.error("missing build_object_point_cloud import", extra={"obj": obj_id, "stage": "pcd"})
        return False

    logger.info("start max_depth=%.3f", float(max_depth_m) if max_depth_m is not None else -1, extra={"obj": obj_id, "stage": "pcd"})
    pcd = build_object_point_cloud(obj_dir, max_depth_m=max_depth_m, verbose=False)
    if pcd is None:
        logger.warning("empty pcd", extra={"obj": obj_id, "stage": "pcd"})
        return False

    # 保存
    if save_point_cloud is None:
        os.makedirs(out_dir, exist_ok=True)
        ok = o3d.io.write_point_cloud(out_path, pcd)
        ok = bool(ok)
    else:
        ok = save_point_cloud(pcd, out_path)

    if ok:
        logger.info("done path=%s points=%d", out_path, int(np.asarray(pcd.points).shape[0]), extra={"obj": obj_id, "stage": "pcd"})
    else:
        logger.error("save failed path=%s", out_path, extra={"obj": obj_id, "stage": "pcd"})
    return ok


