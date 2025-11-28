# -*- coding: utf-8 -*-
import os
import json
import shutil
from typing import Dict, List, Optional, Tuple

from utils import ensure_dir, get_logger


def _safe_link_or_copy(src: str, dst: str) -> bool:
    try:
        if os.path.islink(dst) or os.path.exists(dst):
            return True
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.symlink(src, dst)
            return True
        except Exception:
            shutil.copy2(src, dst)
            return True
    except Exception:
        return False


def _load_json_safe(path: str):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _scene_timestamps(scene_dir: str) -> List[int]:
    # 场景目录下有形如: 123.gt, 123.wide, 123._gt, 123._wide
    fs = os.listdir(scene_dir)
    ids = []
    for name in fs:
        stem = name.split(".")[0]
        if stem.isdigit():
            try:
                ids.append(int(stem))
            except Exception:
                pass
    # 去重
    return sorted(list(set(ids)))


def extract_scene(scene_dir: str, out_base_dir: str) -> Dict[str, int]:
    """
    从单个 scene 目录提取对象级数据到 out_base_dir/<obj_id>/ 结构：
      - wide/<timestamp>/image.png -> 指向 scene/<ts>.wide/image.png
      - gt/<timestamp>/depth.png   -> 指向 scene/<ts>.gt/depth.png
      - info.json: 聚合每帧对象的 K/RT/corners/box_2d_rend 等
    返回统计信息：{"objects": N, "frames": M}
    """
    logger = get_logger("stage_extract")
    ts_ids = _scene_timestamps(scene_dir)
    if not ts_ids:
        logger.warning("no timestamps scene=%s", scene_dir)
        return {"objects": 0, "frames": 0}

    objid_to_records: Dict[str, List[Dict]] = {}

    for ts in ts_ids:
        ts_str = str(ts)
        gt_dir = os.path.join(scene_dir, f"{ts}.gt")
        wide_dir = os.path.join(scene_dir, f"{ts}.wide")
        _gt_dir = os.path.join(scene_dir, f"{ts}._gt")
        # _wide_dir = os.path.join(scene_dir, f"{ts}._wide")  # 如需 size 可用

        # 加载必要元数据
        gt_depth_K = _load_json_safe(os.path.join(gt_dir, "depth", "K.json"))
        gt_RT = _load_json_safe(os.path.join(gt_dir, "RT.json"))
        instances = _load_json_safe(os.path.join(wide_dir, "instances.json"))

        if instances is None:
            continue

        for inst in instances:
            objid = inst.get("id")
            if not objid:
                continue
            rec = {
                "timestamp": ts,
                "corners": inst.get("corners"),
                "box_2d_rend": inst.get("box_2d_rend"),
                "gt_depth_K": gt_depth_K,
                "gt_RT": gt_RT,
            }
            objid_to_records.setdefault(objid, []).append(rec)

    # 写出对象目录与软链/拷贝
    for objid, records in objid_to_records.items():
        obj_dir = os.path.join(out_base_dir, objid)
        ensure_dir(obj_dir)
        ensure_dir(os.path.join(obj_dir, "wide"))
        ensure_dir(os.path.join(obj_dir, "gt"))

        # 链接帧文件
        for rec in records:
            ts = rec["timestamp"]
            # wide image
            src_img = os.path.join(scene_dir, f"{ts}.wide", "image.png")
            dst_img = os.path.join(obj_dir, "wide", str(ts), "image.png")
            _ = _safe_link_or_copy(src_img, dst_img)
            # gt depth
            src_depth = os.path.join(scene_dir, f"{ts}.gt", "depth.png")
            dst_depth = os.path.join(obj_dir, "gt", str(ts), "depth.png")
            _ = _safe_link_or_copy(src_depth, dst_depth)

        # 写 info.json（按时间排序）
        records.sort(key=lambda r: int(r["timestamp"]))
        info_path = os.path.join(obj_dir, "info.json")
        with open(info_path, "w") as f:
            json.dump(records, f)

    logger.info("extract done scene=%s objects=%d", os.path.basename(scene_dir), len(objid_to_records))
    return {"objects": len(objid_to_records), "frames": len(ts_ids)}


def run_extract_all(scenes_root: str, out_base_dir: str, scenes: Optional[List[str]] = None, workers: int = 4) -> None:
    """批量处理所有场景到对象目录。CPU 并发，避免占用 GPU。"""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    logger = get_logger("stage_extract")

    if scenes is None:
        scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
        scenes.sort()

    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for sid in scenes:
            sdir = os.path.join(scenes_root, sid)
            tasks.append(ex.submit(extract_scene, sdir, out_base_dir))
        total_obj = 0
        total_scene = 0
        for fut in as_completed(tasks):
            try:
                stat = fut.result()
                total_obj += int(stat.get("objects", 0))
                total_scene += 1
            except Exception:
                pass
    logger.info("extract all done scenes=%d objects=%d", total_scene, total_obj)



