# -*- coding: utf-8 -*-
"""
原始图像转换模块

该模块负责将PNG格式的原始图像转换为JPEG格式，以便后续处理。
主要功能包括：
1. 支持多种目录布局的图像文件查找
2. PNG到JPEG的格式转换
3. 多线程并行处理提高效率
4. 跳过已存在文件的选项
"""
import os
from concurrent.futures import ThreadPoolExecutor
from typing import List

from PIL import Image

from pipeline_utils import get_logger, ensure_dir


logger = get_logger("stage_rawjpg")

def _convert_one(timestamp: str, wide_dir: str, out_dir: str) -> bool:
    """
    转换单个时间戳的PNG图像为JPEG格式
    
    参数:
        timestamp: 时间戳字符串
        wide_dir: 宽视角图像目录路径
        out_dir: 输出目录路径
    
    返回:
        bool: 转换成功返回True，失败返回False
    
    支持的输入布局:
        1) wide/<timestamp>/image.png
        2) wide/<timestamp>.wide/image.png  
        3) <obj_dir>/<timestamp>.wide/image.png
    
    输出:
        out_dir/<timestamp>.jpg
    """
    try:
        # 兼容两种布局：
        # 1) wide/<timestamp>/image.png
        # 2) <timestamp>.wide/image.png
        ts_dir_1 = os.path.join(wide_dir, timestamp)
        src_png = os.path.join(ts_dir_1, "image.png")
        if not os.path.exists(src_png):
            # 先尝试 wide_dir/<timestamp>.wide
            ts_dir_2a = os.path.join(wide_dir, f"{timestamp}.wide")
            src_png = os.path.join(ts_dir_2a, "image.png")
        if not os.path.exists(src_png):
            # 再尝试 场景目录/<timestamp>.wide
            obj_dir = os.path.dirname(out_dir.rstrip(os.sep))
            ts_dir_2b = os.path.join(obj_dir, f"{timestamp}.wide")
            src_png = os.path.join(ts_dir_2b, "image.png")
            logger.warning("found image.png in %s", src_png)
        if not os.path.exists(src_png):
            return False
        ensure_dir(out_dir)
        out_jpg = os.path.join(out_dir, f"{timestamp}.jpg")
        if os.path.exists(out_jpg):
            return True
        img = Image.open(src_png)
        if img.mode == "RGBA":
            img = img.convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")
        img.save(out_jpg, "JPEG")
        return True
    except Exception:
        return False


def run_rawjpg_for_object(obj_dir: str, obj_id: str, max_workers: int = 4, skip_existing: bool = True) -> bool:
    """
    为单个对象转换所有PNG图像为JPEG格式
    
    参数:
        obj_dir: 对象目录路径
        obj_id: 对象ID标识符
        max_workers: 最大并行工作线程数
        skip_existing: 是否跳过已存在的JPEG文件
    
    返回:
        bool: 至少有一个文件转换成功返回True，全部失败返回False
    
    输入目录结构:
        obj_dir/
        ├── wide/
        │   ├── <timestamp1>/image.png
        │   ├── <timestamp2>/image.png
        │   └── ...
        或
        ├── <timestamp1>.wide/image.png
        ├── <timestamp2>.wide/image.png
        └── ...
    
    输出目录结构:
        obj_dir/
        └── raw_jpg/
            ├── <timestamp1>.jpg
            ├── <timestamp2>.jpg
            └── ...
    """
    # /root/csz/public-data/CA-1M/scenes/48018566/e7760522-a217-4867-8606-39d940c39772
    # by_obj_id
    # /root/csz/public-data/CA-1M/by_obj_id/scenes/48018566/e7760522-a217-4867-8606-39d940c39772
    
    # 检测 wide 目录或 .wide 目录
    wide_dir = os.path.join(obj_dir, "wide")
    out_dir = os.path.join(obj_dir, "raw_jpg")
    # replace scenes/ to by_obj_id/scenes/
    obj_dir = obj_dir.replace("scenes/", "by_obj_id/scenes/")
    
    layout_has_wide = os.path.isdir(wide_dir)
    layout_dotwide = False
    logger.info("start obj_dir=%s obj_id=%s", obj_dir, obj_id, extra={"obj": obj_id, "stage": "rawjpg"})
    if not layout_has_wide:
        # 查找 *.wide 目录
        dotwide_dirs = [d for d in os.listdir(obj_dir) if d.endswith(".wide") and os.path.isdir(os.path.join(obj_dir, d))]
        layout_dotwide = len(dotwide_dirs) > 0
        if not layout_dotwide:
            logger.warning("skip, missing wide or *.wide dirs", extra={"obj": obj_id, "stage": "rawjpg"})
            return False

    ensure_dir(out_dir)
    logger.info("out_dir=%s", out_dir, extra={"obj": obj_id, "stage": "rawjpg"})

    if layout_has_wide:
        timestamps: List[str] = [d for d in os.listdir(wide_dir) if os.path.isdir(os.path.join(wide_dir, d))]
    else:
        # 从 *.wide 目录名恢复 timestamp 字符串
        timestamps = [d[:-5] for d in os.listdir(obj_dir) if d.endswith(".wide") and os.path.isdir(os.path.join(obj_dir, d))]
    if len(timestamps) == 0:
        logger.warning("skip, no timestamps", extra={"obj": obj_id, "stage": "rawjpg"})
        return False

    logger.info("timestamps=%s", timestamps, extra={"obj": obj_id, "stage": "rawjpg"})

    if skip_existing:
        timestamps = [ts for ts in timestamps if not os.path.exists(os.path.join(out_dir, f"{ts}.jpg"))]
        if len(timestamps) == 0:
            logger.info("skip exists all", extra={"obj": obj_id, "stage": "rawjpg"})
            return True

    logger.info("start total_ts=%d", int(len(timestamps)), extra={"obj": obj_id, "stage": "rawjpg"})

    succ = 0
    with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as ex:
        for ok in ex.map(lambda ts: _convert_one(ts, wide_dir, out_dir), timestamps):
            succ += int(bool(ok))

    logger.info("done succ=%d/%d out=%s", int(succ), int(len(timestamps)), out_dir, extra={"obj": obj_id, "stage": "rawjpg"})
    return succ > 0


def run_rawjpg_for_scenes(scenes_dir: str, max_workers: int = 4, skip_existing: bool = True) -> bool:
    """
    为所有场景中的所有对象转换PNG图像为JPEG格式
    
    参数:
        scenes_dir: 场景根目录路径
        max_workers: 最大并行工作线程数
        skip_existing: 是否跳过已存在的JPEG文件
    
    返回:
        bool: 处理完成返回True
    
    输入目录结构:
        scenes_dir/
        ├── scene1/
        │   ├── obj1/
        │   │   ├── wide/
        │   │   │   ├── <timestamp1>/image.png
        │   │   │   └── <timestamp2>/image.png
        │   │   或
        │   │   ├── <timestamp1>.wide/image.png
        │   │   └── <timestamp2>.wide/image.png
        │   └── obj2/
        │       └── ...
        └── scene2/
            └── ...
    
    输出目录结构:
        scenes_dir/
        ├── scene1/
        │   ├── obj1/
        │   │   ├── wide/...
        │   │   └── raw_jpg/
        │   │       ├── <timestamp1>.jpg
        │   │       └── <timestamp2>.jpg
        │   └── obj2/
        │       └── raw_jpg/...
        └── scene2/
            └── ...
    """
    logger = get_logger("stage_rawjpg")
    scene_ids = [d for d in os.listdir(scenes_dir) if os.path.isdir(os.path.join(scenes_dir, d))]
    scene_ids.sort()
    for scene_id in scene_ids:
        logger.info("start scene_id=%s", scene_id, extra={"scene": scene_id, "stage": "rawjpg"})
        obj_ids = [oids for oids in os.listdir(os.path.join(scenes_dir, scene_id)) if os.path.isdir(os.path.join(scenes_dir, scene_id, oids))]
        obj_ids.sort()
        for obj_id in obj_ids:
            logger.info("start obj_id=%s", obj_id, extra={"obj": obj_id, "stage": "rawjpg"})
            run_rawjpg_for_object(os.path.join(scenes_dir, scene_id, obj_id), obj_id, max_workers, skip_existing)
    return True


def run_rawjpg_for_scene(scene_dir: str, max_workers: int = 4, skip_existing: bool = True) -> bool:
    """
    为单个场景中的所有对象转换PNG图像为JPEG格式
    
    参数:
        scene_dir: 场景目录路径
        max_workers: 最大并行工作线程数
        skip_existing: 是否跳过已存在的JPEG文件
    
    返回:
        bool: 至少一个对象有成功转换则返回True
    """
    scene_name = os.path.basename(scene_dir.rstrip('/'))
    logger.info("start scene=%s", scene_name, extra={"stage": "rawjpg", "scene": scene_name})
    if not os.path.isdir(scene_dir):
        logger.warning("skip non-directory scene: %s", scene_dir, extra={"stage": "rawjpg", "scene": scene_name})
        return False
    obj_ids = [oids for oids in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, oids))]
    obj_ids.sort()
    any_success = False
    for obj_id in obj_ids:
        ok = run_rawjpg_for_object(os.path.join(scene_dir, obj_id), obj_id, max_workers, skip_existing)
        any_success = any_success or bool(ok)
    logger.info("scene done=%s any_success=%s", scene_name, str(any_success), extra={"stage": "rawjpg", "scene": scene_name})
    return any_success


def run_rawjpg_for_scenes_sharded(scenes_dir: str, host_index: int, total_hosts: int, max_workers: int = 4, skip_existing: bool = True) -> bool:
    """
    多主机分片处理raw_jpg转换（按场景维度轮询分片）。
    
    参数:
        scenes_dir: 场景根目录
        host_index: 当前主机索引（0-based）
        total_hosts: 主机总数
        max_workers: 每个对象处理的线程数
        skip_existing: 是否跳过已存在JPEG
    
    返回:
        bool: 至少一个场景成功则返回True
    """
    try:
        all_scenes = [d for d in os.listdir(scenes_dir) if os.path.isdir(os.path.join(scenes_dir, d))]
        # 过滤掉 .tar 之类的文件
        all_scenes = [d for d in all_scenes if not d.endswith(".tar")]
        all_scenes.sort()
    except Exception:
        return False

    shard = all_scenes[host_index::total_hosts] if total_hosts and total_hosts > 1 else all_scenes
    success_any = False
    for scene in shard:
        ok = run_rawjpg_for_scene(os.path.join(scenes_dir, scene), max_workers=max_workers, skip_existing=skip_existing)
        success_any = success_any or bool(ok)
    return success_any