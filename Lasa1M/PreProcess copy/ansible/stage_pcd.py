"""
点云生成阶段 (PCD Stage)

该模块负责从场景数据生成点云文件，支持多主机分片处理。

输入:
    - 场景目录结构 (scenes_dir):
        scenes_dir/
        ├── scene1/
        │   ├── obj1/
        │   │   ├── wide/<timestamp>/image.png
        │   │   ├── gt/<timestamp>/depth.png
        │   │   └── info.json
        │   └── obj2/
        │       └── ...
        └── scene2/
            └── ...

输出:
    - 在每个对象目录下生成点云文件:
        scenes_dir/
        └── scene1/
            └── obj1/
                ├── wide/...
                ├── gt/...
                ├── info.json
                └── pcds/
                    └── obj1.ply  # 生成的点云文件

依赖:
    - Scripts/Preprocess_PCD.py 中的 process_scene 函数
    - open3d, numpy
"""

import os
import sys
from typing import Optional
import numpy as np
import open3d as o3d
from pipeline_utils import get_logger

# 允许从本目录下的 Scripts 导入实现（与当前仓库结构一致）
SCRIPTS_DIR = os.path.join(os.path.dirname(__file__), "Scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.append(SCRIPTS_DIR)

try:
    from Preprocess_PCD import process_scene  # type: ignore
except Exception:
    process_scene = None  # type: ignore

def _acquire_scene_lock(scene_dir: str) -> Optional[str]:
    """尝试获取场景级锁，返回锁文件路径；若已被占用返回 None。"""
    lock_path = os.path.join(scene_dir, ".pcd.lock")
    try:
        fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
        return lock_path
    except FileExistsError:
        return None


def _has_any_mask(scene_dir: str) -> bool:
    """粗略检测是否已存在任一对象的 mask 结果。"""
    try:
        for name in os.listdir(scene_dir):
            p = os.path.join(scene_dir, name)
            if not os.path.isdir(p):
                continue
            mdir = os.path.join(p, "mask")
            if os.path.isdir(mdir):
                for f in os.listdir(mdir):
                    if f.lower().endswith(".png"):
                        return True
        return False
    except Exception:
        return False


def run_pcd_for_scene(scene_dir: str, skip_existing: bool = True) -> bool:
    """
    为单个场景生成点云文件
    
    Args:
        scene_dir: 场景目录路径，包含多个对象子目录
        
    Returns:
        bool: 处理成功返回 True，失败返回 False
        
    输入目录结构:
        scene_dir/
        ├── obj1/
        │   ├── wide/<timestamp>/image.png
        │   ├── gt/<timestamp>/depth.png
        │   └── info.json
        └── obj2/
            └── ...
            
    输出:
        在每个对象目录下生成 pcds/obj_id.ply 点云文件
    """
    logger = get_logger("stage_pcd")
    logger.info("start scene_dir=%s", scene_dir, extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})

    # 已完成输出快速跳过（幂等）
    if skip_existing:
        scene_ply = os.path.join(scene_dir, "scene.ply")
        if os.path.exists(scene_ply) and _has_any_mask(scene_dir):
            logger.info("skip existing scene outputs: %s", scene_dir, extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
            return True

    # 获取场景锁，避免多进程/多次 ansible 并发到同一 scene
    lock_path: Optional[str] = _acquire_scene_lock(scene_dir)
    if lock_path is None:
        logger.info("skip scene due to lock exists: %s", scene_dir, extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
        return False
    
    if process_scene is None:
        logger.error("process_scene function not imported correctly", extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
        return False
    
    if not os.path.exists(scene_dir):
        logger.error("scene_dir does not exist: %s", scene_dir, extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
        return False
    
    try:
        # 检查场景目录结构
        obj_dirs = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
        logger.info("found %d object directories in scene", len(obj_dirs), extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
        
        if len(obj_dirs) == 0:
            logger.warning("no object directories found in scene", extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
            return False
        
        process_scene(scene_dir)
        logger.info("successfully completed scene processing", extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
        return True
    except Exception as e:
        logger.error("failed to process scene: %s", str(e), extra={"scene": os.path.basename(scene_dir), "stage": "pcd"})
        return False
    finally:
        try:
            if lock_path and os.path.exists(lock_path):
                os.remove(lock_path)
        except Exception:
            pass

# def run_pcd_for_scenes(scenes_dir: str) -> bool:
#     scene_ids = os.listdir(scenes_dir)
#     scene_ids.sort()
#     for scene_id in scene_ids:
#         run_pcd_for_scene(os.path.join(scenes_dir, scene_id))
#     return True

def run_pcd_for_scenes_sharded(scenes_dir: str, host_index: int, total_hosts: int) -> bool:
    """
    多主机分片处理所有场景的点云生成
    
    Args:
        scenes_dir: 场景根目录路径
        host_index: 当前主机索引 (0-based)
        total_hosts: 总主机数量
        
    Returns:
        bool: 至少有一个场景处理成功返回 True，全部失败返回 False
        
    输入目录结构:
        scenes_dir/
        ├── scene1/
        │   ├── obj1/
        │   │   ├── wide/<timestamp>/image.png
        │   │   ├── gt/<timestamp>/depth.png
        │   │   └── info.json
        │   └── obj2/
        │       └── ...
        └── scene2/
            └── ...
            
    输出:
        在每个对象目录下生成点云文件:
        scenes_dir/
        └── scene1/
            └── obj1/
                ├── wide/...
                ├── gt/...
                ├── info.json
                └── pcds/
                    └── obj1.ply  # 生成的点云文件
                    
    分片逻辑:
        使用轮询方式分配场景到不同主机:
        - 主机0处理: scene[0], scene[total_hosts], scene[2*total_hosts], ...
        - 主机1处理: scene[1], scene[1+total_hosts], scene[1+2*total_hosts], ...
        - 以此类推
    """
    logger = get_logger("stage_pcd")
    logger.info("start host_index=%d total_hosts=%d", host_index, total_hosts, extra={"stage": "pcd"})
    logger.info("scenes_dir=%s", scenes_dir, extra={"stage": "pcd"})
    
    try:
        scenes = os.listdir(scenes_dir)
        logger.info("found %d total scenes in %s", len(scenes), scenes_dir, extra={"stage": "pcd"})
    except Exception as e:
        logger.error("failed to list scenes_dir=%s: %s", scenes_dir, str(e), extra={"stage": "pcd"})
        return False
    
    scenes.sort()
    # 
    # 这里通过步进切片的方式，将 scenes 按照 host_index 和 total_hosts 进行分片，实现多主机并行处理。
    # 例如，host_index=0 时会处理第 0, total_hosts, 2*total_hosts, ... 个场景，host_index=1 时处理第 1, 1+total_hosts, ... 个场景。
    scenes = scenes[host_index::total_hosts]
    logger.info("after sharding: host_index=%d will process %d scenes: %s", host_index, len(scenes), scenes[:5] if len(scenes) > 5 else scenes, extra={"stage": "pcd"})
    
    success_count = 0
    for i, scene in enumerate(scenes):
        scene_path = os.path.join(scenes_dir, scene)
        logger.info("processing scene %d/%d: %s", i+1, len(scenes), scene_path, extra={"stage": "pcd", "scene": scene})
        try:
            if not os.path.isdir(scene_path):
                logger.warning("skip non-directory: %s", scene_path, extra={"stage": "pcd", "scene": scene})
                continue
            result = run_pcd_for_scene(scene_path)
            if result:
                success_count += 1
                logger.info("successfully processed scene: %s (%d/%d)", scene, success_count, len(scenes), extra={"stage": "pcd", "scene": scene})
            else:
                logger.error("failed to process scene: %s", scene, extra={"stage": "pcd", "scene": scene})
        except Exception as e:
            logger.error("exception processing scene %s: %s", scene, str(e), extra={"stage": "pcd", "scene": scene})
    
    logger.info("completed processing: %d/%d scenes successful", success_count, len(scenes), extra={"stage": "pcd"})
    return success_count > 0