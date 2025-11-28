"""
Stage: Align Scene (对象mesh与场景点云配准)

直接调用 run_align_20251104_0347.py 的 process_once 函数进行配准
"""

from __future__ import annotations

import os
import sys
import json
from typing import List
from tqdm import tqdm
import torch
from pipeline_utils import get_logger

# 全局模型实例（在 worker 中初始化一次）
_MODELS_INITIALIZED = False


def init_align_models_once(device: str = "cuda") -> None:
    """初始化配准所需的模型（全局只调用一次）"""
    global _MODELS_INITIALIZED
    if _MODELS_INITIALIZED:
        return
    
    logger = get_logger("stage_align_scene")
    logger.info("Initializing alignment models on device=%s", device)
    
    # 添加 reconviagen-private 路径（run_align_xxx.py 所在目录）
    reconviagen_dir = os.path.join(os.path.dirname(__file__), "..", "..", "reconviagen-private")
    reconviagen_dir = os.path.abspath(reconviagen_dir)
    if reconviagen_dir not in sys.path:
        sys.path.insert(0, reconviagen_dir)
    
    # 添加 wheels 路径
    wheels_dir = os.path.join(reconviagen_dir, "wheels")
    if wheels_dir not in sys.path:
        sys.path.append(wheels_dir)
    
    for submodule in ['vggt', 'dust3r', 'mast3r']:
        submodule_path = os.path.join(wheels_dir, submodule)
        if os.path.exists(submodule_path) and submodule_path not in sys.path:
            sys.path.append(submodule_path)
    
    os.environ['SPCONV_ALGO'] = 'native'
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    original_cwd = os.getcwd()
    os.chdir(reconviagen_dir)
    # 导入并初始化模型
    # from trellis.pipelines import TrellisVGGTTo3DPipeline
    from wheels.mast3r.model import AsymmetricMASt3R
    from wheels.vggt.vggt.models.vggt import VGGT
    import run_align_20251104_0347 as run_align
    
    # 保存当前目录，切换到 reconviagen-private 目录
    # 因为模型初始化时使用了相对路径（如 weights/dreamsim）
    
    
    try:
        logger.info("Loading VGGT and MASt3R models...")

        VGGT_dtype = torch.float32
        VGGT_model = VGGT.from_pretrained("Stable-X/vggt-object-v0-1")
        VGGT_model = VGGT_model.to("cuda")
        del VGGT_model.depth_head
        del VGGT_model.track_head
        VGGT_model.eval()

        # run_align_20251104_0347.pipeline = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
        # run_align_20251104_0347.pipeline.VGGT_model.cuda()
        run_align.VGGT_model = VGGT_model
        
        run_align.mast3r_model = AsymmetricMASt3R.from_pretrained(
            "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
        ).cuda().eval()
        
        _MODELS_INITIALIZED = True
        logger.info("Alignment models initialized successfully")
    finally:
        # 恢复原始目录
        os.chdir(original_cwd)
        logger.debug("Restored working directory to: %s", original_cwd)


def _merge_scene_outputs(scene_out_root: str, scene_id: str) -> None:
    """合并场景下所有对象的配准结果
    
    生成三个场景级别的文件：
    - scene_refine_aligned.glb: 所有对齐后的mesh
    - scene_refine_aligned_all.glb: mesh + GT点云
    - scene_gt.glb: 仅GT点云
    
    Args:
        scene_out_root: 场景输出目录（包含多个对象子目录）
        scene_id: 场景ID
    """
    logger = get_logger("stage_align_scene")
    
    try:
        import trimesh
        import open3d as o3d
        import numpy as np
    except ImportError as e:
        logger.error("Failed to import required packages: %s", str(e))
        return
    
    logger.info("Merging scene outputs: %s", scene_id)
    
    scene_all = trimesh.Scene()      # mesh + 点云
    scene_pred = trimesh.Scene()     # 仅 mesh
    scene_gt = trimesh.Scene()       # 仅点云
    
    merged_count = 0
    
    # 遍历所有对象目录
    obj_dirs = [d for d in os.listdir(scene_out_root) 
                if os.path.isdir(os.path.join(scene_out_root, d))]
    
    for obj_name in obj_dirs:
        obj_dir = os.path.join(scene_out_root, obj_name)
        aligned_glb = os.path.join(obj_dir, "aligned.glb")
        gt_pcd = os.path.join(obj_dir, "gt_pcd.ply")
        
        # 检查必需文件
        if not os.path.exists(aligned_glb) or not os.path.exists(gt_pcd):
            continue
        
        try:
            # 加载 mesh
            mesh = trimesh.load(aligned_glb, process=False, force="mesh")
            
            # 检查 mesh 是否有效
            if np.isnan(mesh.vertices).any():
                logger.warning("Skip object with NaN vertices: %s", obj_name)
                continue
            
            # 加载点云
            pcd = o3d.io.read_point_cloud(gt_pcd)
            points = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors)
            
            # 检查点云是否为空
            if len(points) == 0:
                logger.warning("Skip object with empty point cloud: %s", obj_name)
                continue
            
            # 转换颜色格式 RGB -> BGR（trimesh 使用 RGB）
            if len(colors) > 0:
                colors = colors[:, [2, 1, 0]]  # BGR to RGB
            
            # 创建点云 mesh
            point_mesh = trimesh.PointCloud(points, colors=colors)
            
            # 添加到场景
            scene_all.add_geometry(mesh)
            scene_all.add_geometry(point_mesh)
            scene_pred.add_geometry(mesh)
            scene_gt.add_geometry(point_mesh)
            
            merged_count += 1
            
        except Exception as e:
            logger.warning("Failed to merge object %s: %s", obj_name, str(e))
            continue
    
    if merged_count == 0:
        logger.warning("No objects merged for scene %s", scene_id)
        return
    
    # 导出场景文件
    try:
        scene_pred.export(os.path.join(scene_out_root, "scene_refine_aligned.glb"))
        logger.info("Exported scene_refine_aligned.glb: %d objects", merged_count)
    except Exception as e:
        logger.error("Failed to export scene_refine_aligned.glb: %s", str(e))
    
    try:
        scene_all.export(os.path.join(scene_out_root, "scene_refine_aligned_all.glb"))
        logger.info("Exported scene_refine_aligned_all.glb: %d objects", merged_count)
    except Exception as e:
        logger.error("Failed to export scene_refine_aligned_all.glb: %s", str(e))
    
    try:
        scene_gt.export(os.path.join(scene_out_root, "scene_gt.glb"))
        logger.info("Exported scene_gt.glb: %d objects", merged_count)
    except Exception as e:
        logger.error("Failed to export scene_gt.glb: %s", str(e))
    
    # 打印场景统计信息
    try:
        debug_scene = trimesh.load(os.path.join(scene_out_root, "scene_refine_aligned.glb"), force="mesh")
        logger.info(
            "Scene %s merged mesh stats: vertices_max=%.3f, vertices_min=%.3f",
            scene_id,
            float(debug_scene.vertices.max()),
            float(debug_scene.vertices.min()),
        )
    except Exception:
        pass


def check_object_ready(obj_dir: str, obj_id: str) -> bool:
    """检查对象是否准备好进行配准"""
    # 检查必需的输入
    if not os.path.exists(f"{obj_dir}/masked_image/sam_mask_sam2"):
        return False
    
    names = os.listdir(f"{obj_dir}/masked_image/sam_mask_sam2")
    names = [x.split(".")[0] for x in names if x.endswith(".png")]
    if len(names) == 0:
        return False
    
    # 检查图像和深度图
    for name in names:
        img_path = f"{obj_dir}/masked_image/sam_mask_sam2/{name}.png"
        depth_path = f"{obj_dir}/gt/{name}/depth.png"
        if not os.path.exists(img_path) or not os.path.exists(depth_path):
            return False
    
    # 检查生成的mesh和gaussian
    if not os.path.exists(f"{obj_dir}/output/sample.ply"):
        return False
    if not os.path.exists(f"{obj_dir}/output/sample.glb"):
        return False
    
    # 检查点云GT
    if not os.path.exists(f"{obj_dir}/pcds/{obj_id}.ply"):
        return False
    
    # 检查info.json
    if not os.path.exists(f"{obj_dir}/info.json"):
        return False
    
    return True


def run_align_scene_for_scene(
    scene_dir: str,
    output_root: str,
    scene_id: str,
    skip_existing: bool = True,
) -> None:
    """对场景下的所有对象执行配准
    
    直接调用 run_align_20251104_0347.process_once 进行配准
    
    Args:
        scene_dir: 场景输入目录（包含多个对象子目录）
        output_root: 输出根目录（独立于输入目录）
        scene_id: 场景ID
        skip_existing: 跳过已有输出
    """
    logger = get_logger("stage_align_scene")
    
    # 模型已在 GPU worker 启动时初始化
    if not _MODELS_INITIALIZED:
        logger.error("Models not initialized! Call init_align_models_once first.")
        return
    
    logger.info("Processing scene: %s", scene_dir)
    
    # 导入 process_once 函数
    try:
        from run_align_20251104_0347 import process_once
    except Exception as e:
        logger.error("Failed to import process_once: %s", str(e))
        return
    
    # 查找对象目录
    try:
        obj_ids = os.listdir(scene_dir)
        obj_ids = [x for x in obj_ids if os.path.isdir(os.path.join(scene_dir, x))]
        # 排除特殊目录
        obj_ids = [x for x in obj_ids if x not in ["aligned", "instances.json", "scene.ply"]]
    except Exception as e:
        logger.error("Failed to list objects in scene %s: %s", scene_dir, str(e))
        return
    
    logger.info("Found %d objects in scene %s", len(obj_ids), os.path.basename(scene_dir))
    
    # 检查哪些对象已准备好
    ready_obj_ids = []
    for obj_id in tqdm(obj_ids, desc="Checking objects"):
        obj_dir = os.path.join(scene_dir, obj_id)
        if check_object_ready(obj_dir, obj_id):
            ready_obj_ids.append(obj_id)
        else:
            logger.debug("Object not ready: %s", obj_id)
    
    logger.info("Ready objects: %d / %d", len(ready_obj_ids), len(obj_ids))
    
    # 创建输出目录（在独立的输出根目录下）
    scene_out_root = os.path.join(output_root, scene_id)
    os.makedirs(scene_out_root, exist_ok=True)
    logger.info("Output directory: %s", scene_out_root)
    
    # 处理每个对象
    success_count = 0
    skip_count = 0
    fail_count = 0
    
    for obj_id in ready_obj_ids:
        obj_dir = os.path.join(scene_dir, obj_id)
        out_dir = os.path.join(scene_out_root, obj_id)
        
        # 检查是否跳过
        if skip_existing and os.path.exists(os.path.join(out_dir, "aligned.glb")):
            logger.info("Skip existing: %s", obj_id)
            skip_count += 1
            continue
        
        # 调用 process_once 执行配准
        try:
            logger.info("Aligning object: %s", obj_id)
            process_once(
                input_root=obj_dir,
                output_root=out_dir,
                obj_id=obj_id,
                filter_poor_images=True,  # 自动过滤质量差的图像
                debug=False,  # 生产环境不开启debug
            )
            
            # 检查是否成功生成输出
            if os.path.exists(os.path.join(out_dir, "aligned.glb")):
                logger.info("Successfully aligned: %s", obj_id)
                success_count += 1
            else:
                logger.warning("Alignment completed but no output: %s", obj_id)
                fail_count += 1
        except Exception as e:
            logger.error("Failed to align object %s: %s", obj_id, str(e), exc_info=True)
            fail_count += 1
    
    logger.info(
        "Scene %s completed: success=%d, skip=%d, fail=%d, total=%d",
        os.path.basename(scene_dir),
        success_count,
        skip_count,
        fail_count,
        len(ready_obj_ids),
    )
    
    # 生成场景级别的合并文件
    if success_count > 0:
        try:
            logger.info("Generating scene-level merged files for scene %s", scene_id)
            _merge_scene_outputs(scene_out_root, scene_id)
        except Exception as e:
            logger.warning("Failed to generate scene-level merged files: %s", str(e))
