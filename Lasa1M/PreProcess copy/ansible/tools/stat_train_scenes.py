#!/usr/bin/env python3
from __future__ import annotations

import os
import sys
import json
import statistics
from typing import Dict, List


def is_dir(p: str) -> bool:
    try:
        return os.path.isdir(p)
    except Exception:
        return False


def list_dirs(p: str) -> List[str]:
    try:
        return [d for d in os.listdir(p) if is_dir(os.path.join(p, d))]
    except Exception:
        return []


def main() -> int:
    root = sys.argv[1] if len(sys.argv) > 1 else \
        os.path.expanduser('~/public-data/CA-1M/by_obj_id/train_scenes')

    out: Dict[str, object] = {}
    scenes = list_dirs(root)
    scenes.sort()
    out["scenes_root"] = root
    out["scenes_total"] = len(scenes)

    per_scene_objects: List[int] = []
    total_objects = 0
    scenes_zero_objects: List[str] = []

    # Counters for object sub-contents
    obj_has_raw = 0
    obj_has_sam_mask = 0
    obj_has_sam2 = 0
    obj_has_d818 = 0

    for s in scenes:
        sdir = os.path.join(root, s)
        objs = list_dirs(sdir)
        cnt = len(objs)
        per_scene_objects.append(cnt)
        total_objects += cnt
        if cnt == 0:
            scenes_zero_objects.append(s)
            continue
        for oid in objs:
            od = os.path.join(sdir, oid)
            if is_dir(os.path.join(od, 'raw_jpg')) or is_dir(os.path.join(od, 'wide')):
                obj_has_raw += 1
            if is_dir(os.path.join(od, 'sam_mask')):
                obj_has_sam_mask += 1
            if is_dir(os.path.join(od, 'sam_mask_sam2')):
                obj_has_sam2 += 1
            if is_dir(os.path.join(od, 'd_818_geo_fused_masks')):
                obj_has_d818 += 1

    out["objects_total"] = total_objects
    if len(per_scene_objects) > 0:
        out["objects_per_scene_avg"] = round(total_objects / float(len(per_scene_objects)), 3)
        out["objects_per_scene_min"] = min(per_scene_objects)
        out["objects_per_scene_max"] = max(per_scene_objects)
        try:
            out["objects_per_scene_median"] = statistics.median(per_scene_objects)
        except Exception:
            out["objects_per_scene_median"] = None
    else:
        out["objects_per_scene_avg"] = 0
        out["objects_per_scene_min"] = 0
        out["objects_per_scene_max"] = 0
        out["objects_per_scene_median"] = 0

    out["scenes_with_zero_objects"] = len(scenes_zero_objects)

    # Coverage of subfolders within objects
    out["objects_with_raw_jpg_or_wide"] = obj_has_raw
    out["objects_with_sam_mask"] = obj_has_sam_mask
    out["objects_with_sam_mask_sam2"] = obj_has_sam2
    out["objects_with_d_818_geo_fused_masks"] = obj_has_d818

    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

