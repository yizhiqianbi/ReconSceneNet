import os
import json
import shutil
from typing import Dict, List, Optional, Tuple

from pipeline_utils import ensure_dir, get_logger


def _safe_link_or_copy(src: str, dst: str) -> bool:
    """
    安全地创建软链接或复制文件
    
    Args:
        src: 源文件路径
        dst: 目标文件路径
        
    Returns:
        bool: 操作是否成功
    """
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
    """
    安全地加载JSON文件
    
    Args:
        path: JSON文件路径
        
    Returns:
        dict or None: JSON数据，失败时返回None
    """
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _scene_timestamps(scene_dir: str) -> List[int]:
    """
    从场景目录中提取时间戳ID
    
    Args:
        scene_dir: 场景目录路径
        
    Returns:
        List[int]: 排序后的时间戳列表
        
    Note:
        场景目录下有形如: 123.gt, 123.wide, 123._gt, 123._wide 的文件
    """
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


def extract_scene(scene_dir: str, out_base_dir: str, scene_name: str) -> Dict[str, int]:
    """
    从单个场景目录提取对象级数据到指定输出目录
    
    Args:
        scene_dir: 输入场景目录路径
        out_base_dir: 输出基础目录路径
        scene_name: 场景名称
        
    Returns:
        Dict[str, int]: 统计信息，包含 "objects" 和 "frames" 数量
        
    输出目录结构:
        out_base_dir/
        └── <scene_name>/
            └── <obj_id>/
                ├── wide/
                │   └── <timestamp>/
                │       └── image.png  -> 软链接到 scene/<ts>.wide/image.png
                ├── gt/
                │   └── <timestamp>/
                │       └── depth.png  -> 软链接到 scene/<ts>.gt/depth.png
                └── info.json  -> 聚合每帧对象的 K/RT/corners/box_2d_rend 等信息
    """
    ca1m_filter_json = os.path.join(scene_dir, "ca1m_filter.json")
    
    # 加载过滤后的对象ID列表
    filter_data = _load_json_safe(ca1m_filter_json)
    if filter_data is None:
        logger = get_logger("stage_extract")
        logger.warning("ca1m_filter.json not found or invalid in scene=%s", scene_dir)
        return {"objects": 0, "frames": 0}
    
    filtered_obj_ids = set(filter_data.get("filtered_obj_ids", []))
    if not filtered_obj_ids:
        logger = get_logger("stage_extract")
        logger.warning("no filtered_obj_ids in scene=%s", scene_dir)
        return {"objects": 0, "frames": 0}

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
            if not objid or objid not in filtered_obj_ids:
                continue
            rec = {
                "timestamp": ts,
                "corners": inst.get("corners"),
                "box_2d_rend": inst.get("box_2d_rend"),
                "gt_depth_K": gt_depth_K,
                "gt_RT": gt_RT,
            }
            objid_to_records.setdefault(objid, []).append(rec)

    # 创建场景目录
    scene_out_dir = os.path.join(out_base_dir, scene_name)
    ensure_dir(scene_out_dir)

    # 写出对象目录与软链/拷贝
    for objid, records in objid_to_records.items():
        obj_dir = os.path.join(scene_out_dir, objid)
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

    logger.info("extract done scene=%s objects=%d", scene_name, len(objid_to_records))
    return {"objects": len(objid_to_records), "frames": len(ts_ids)}


def run_extract_all(scenes_root: str, out_base_dir: str, scenes: Optional[List[str]] = None, workers: int = 4) -> None:
    """
    批量处理所有场景到对象目录结构
    
    Args:
        scenes_root: 输入场景根目录路径
        out_base_dir: 输出基础目录路径
        scenes: 可选的场景列表，如果为None则处理所有场景
        workers: 并发工作线程数
        
    输出目录结构:
        out_base_dir/
        ├── <scene1>/
        │   ├── <obj_id1>/
        │   │   ├── wide/<timestamp>/image.png
        │   │   ├── gt/<timestamp>/depth.png
        │   │   └── info.json
        │   └── <obj_id2>/
        │       ├── wide/<timestamp>/image.png
        │       ├── gt/<timestamp>/depth.png
        │       └── info.json
        └── <scene2>/
            └── ...
            
    Note:
        使用CPU并发处理，避免占用GPU资源
    """
    print(f"run_extract_all scenes_root={scenes_root} out_base_dir={out_base_dir} scenes={scenes} workers={workers}")
    from concurrent.futures import ThreadPoolExecutor, as_completed
    print(f"run_extract_all scenes_root={scenes_root} out_base_dir={out_base_dir} scenes={scenes} workers={workers}")
    logger = get_logger("stage_extract")

    if scenes is None:
        scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
        # 非tar的文件夹
        scenes = [d for d in scenes if not d.endswith(".tar")]

        # scenes.sort()

    scenes_cpy = scenes.copy()
    tasks = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        for sid in scenes:
            sdir = os.path.join(scenes_root, sid)
            tasks.append(ex.submit(extract_scene, sdir, out_base_dir, sid))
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

