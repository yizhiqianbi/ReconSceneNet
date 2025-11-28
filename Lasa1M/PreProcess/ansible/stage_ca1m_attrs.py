import os
import json
from typing import Dict, Any, List, Optional

from pipeline_utils import get_logger


def _find_filter_json_for_scene(scene_dir: str) -> Optional[str]:
    """Find ca1m_filter json for a scene path, being resilient to layout/names."""
    # Try multiple names and mappings
    candidates: List[str] = []
    for base in ("ca1m_filter_result.json", "ca1m_filter.json"):
        candidates.append(os.path.join(scene_dir, base))
    # Map by_obj_id/scenes -> scenes, by_obj_id/train_scenes -> train_scenes
    mapped = []
    for p in list(candidates):
        if "by_obj_id/scenes" in p:
            mapped.append(p.replace("by_obj_id/scenes", "scenes"))
        if "by_obj_id/train_scenes" in p:
            mapped.append(p.replace("by_obj_id/train_scenes", "train_scenes"))
    candidates.extend(mapped)

    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def _collect_obj_attributes(filter_obj: Dict[str, Any], obj_id: str) -> Dict[str, Any]:
    """Extract attributes for an obj_id from a ca1m_filter json payload.

    Strategy:
    - If there is a mapping keyed by *_by_id, pick value for obj_id.
    - Special-case: matched_objects_by_id: list of candidates (keep as-is).
    - Be robust to string/int keys.
    """
    out: Dict[str, Any] = {}
    # normalize obj_id access (string keys)
    oid_alt = str(obj_id)

    # matched items
    mob = filter_obj.get("matched_objects_by_id")
    if isinstance(mob, dict) and (oid_alt in mob):
        out["matched_objects"] = mob.get(oid_alt)

    # generic *_by_id mappings
    for k, v in filter_obj.items():
        if not isinstance(v, dict):
            continue
        if not (k.endswith("_by_id") or k.endswith("_by_obj_id") or k.endswith("by_id")):
            continue
        if oid_alt in v:
            out[k] = v.get(oid_alt)

    # keep some global thresholds or metadata if helpful
    for meta_key in ("config", "params", "meta", "timestamp", "version"):
        if meta_key in filter_obj and meta_key not in out:
            out[meta_key] = filter_obj.get(meta_key)

    return out


def run_ca1m_attrs_for_scene(scene_dir: str) -> bool:
    """Extract per-object attribute JSONs for a scene.

    Writes each object to: <scene>/<obj_id>/ca1m_attrs.json
    """
    logger = get_logger("ca1m_attrs")
    scene_name = os.path.basename(scene_dir.rstrip('/'))
    if not os.path.isdir(scene_dir):
        logger.warning("skip non-directory scene: %s", scene_dir)
        return False

    try:
        obj_ids = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
        obj_ids.sort()
    except Exception as e:
        logger.error("list objects failed scene=%s err=%s", scene_dir, str(e))
        return False

    filt_path = _find_filter_json_for_scene(scene_dir)
    if filt_path is None:
        logger.warning("no ca1m_filter json found for scene=%s", scene_name)
        return False

    try:
        with open(filt_path, "r") as f:
            payload = json.load(f)
    except Exception as e:
        logger.error("read filter json failed: %s err=%s", filt_path, str(e))
        return False

    ok_any = False
    for oid in obj_ids:
        try:
            attrs = _collect_obj_attributes(payload, oid)
            out_path = os.path.join(scene_dir, oid, "ca1m_attrs.json")
            with open(out_path, "w") as fw:
                json.dump({
                    "scene": scene_name,
                    "obj_id": oid,
                    "source": os.path.basename(filt_path),
                    "attributes": attrs,
                }, fw, ensure_ascii=False, indent=2)
            ok_any = True
        except Exception as e:
            logger.warning("write attrs failed obj=%s scene=%s err=%s", oid, scene_name, str(e))

    return ok_any


def run_ca1m_attrs_for_scenes_sharded(scenes_dir: str, host_index: int, total_hosts: int) -> bool:
    logger = get_logger("ca1m_attrs")
    try:
        all_scenes = [d for d in os.listdir(scenes_dir) if os.path.isdir(os.path.join(scenes_dir, d))]
        all_scenes.sort()
    except Exception as e:
        logger.error("list scenes failed: %s", str(e))
        return False
    shard = all_scenes[host_index::total_hosts] if total_hosts and total_hosts > 1 else all_scenes
    ok_any = False
    for s in shard:
        ok = run_ca1m_attrs_for_scene(os.path.join(scenes_dir, s))
        ok_any = ok_any or ok
    return ok_any

