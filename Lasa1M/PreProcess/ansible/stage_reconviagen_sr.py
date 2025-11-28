from __future__ import annotations

import os
import sys
from typing import List
import numpy as np
from PIL import Image

from pipeline_utils import get_logger


# 全局标记，确保模型只加载一次
_MODELS_INITIALIZED = False


def init_reconviagen_models_once(device: str = "cuda") -> None:
    """初始化 ReconViaGen 模型（全局只调用一次，由 GPU worker 调用）"""
    global _MODELS_INITIALIZED
    if _MODELS_INITIALIZED:
        return
    
    logger = get_logger("stage_reconviagen")
    logger.info("Initializing ReconViaGen models on device=%s", device)
    
    # 添加 reconviagen 路径
    reconviagen_dir = os.path.join(os.path.dirname(__file__), "..", "..", "reconviagen-private")
    reconviagen_dir = os.path.abspath(reconviagen_dir)
    if reconviagen_dir not in sys.path:
        sys.path.insert(0, reconviagen_dir)
    
    # 添加 wheels 路径（app_fine_no_frontend.py 需要）
    wheels_dir = os.path.join(reconviagen_dir, "wheels")
    if wheels_dir not in sys.path:
        sys.path.append(wheels_dir)
    
    # 添加 wheels 子模块路径
    for submodule in ['vggt', 'dust3r', 'mast3r']:
        submodule_path = os.path.join(wheels_dir, submodule)
        if os.path.exists(submodule_path) and submodule_path not in sys.path:
            sys.path.append(submodule_path)
    
    # 设置环境变量（app_fine_no_frontend.py 需要）
    os.environ['SPCONV_ALGO'] = 'native'
    # 设置 PyTorch CUDA 内存分配策略，减少碎片化
    os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'
    
    # 导入 app_fine_no_frontend
    import app_fine_no_frontend
    
    # 手动初始化模型（因为 __main__ 块在导入时不执行）
    # 需要在 reconviagen-private 目录下初始化（因为使用相对路径如 weights/dreamsim）
    logger.info("Loading Trellis / VGGT / BiRefNet / DreamSim models (MASt3R disabled)...")
    from trellis.pipelines import TrellisVGGTTo3DPipeline
    # from wheels.mast3r.model import AsymmetricMASt3R  # 注释掉，节省显存
    
    # 保存当前目录，切换到 reconviagen-private 目录
    original_cwd = os.getcwd()
    os.chdir(reconviagen_dir)
    
    try:
        app_fine_no_frontend.pipeline = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
        app_fine_no_frontend.pipeline.cuda()
        app_fine_no_frontend.pipeline.VGGT_model.cuda()
        app_fine_no_frontend.pipeline.birefnet_model.cuda()
        app_fine_no_frontend.pipeline.dreamsim_model.cuda()
        
        # 注释掉 MASt3R，节省显存
        # app_fine_no_frontend.mast3r_model = AsymmetricMASt3R.from_pretrained(
        #     "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
        # ).cuda().eval()
        app_fine_no_frontend.mast3r_model = None  # 设为 None
    finally:
        # 恢复原始目录
        os.chdir(original_cwd)
    
    _MODELS_INITIALIZED = True
    logger.info("ReconViaGen models initialized successfully")


def filter_images_by_boundary_and_count(
    images: List[Image.Image],
    min_images: int = 3,
    max_images: int = 6,
    threshold: int = 10
) -> List[Image.Image]:
    """
    过滤图片：删除接触边界的图片，并降采样到指定数量
    
    逻辑：
    1. 如果 < min_images，返回空列表
    2. 如果 <= max_images，直接返回
    3. 如果 > max_images：
       - 计算每张图片前景接触边界的像素数
       - 优先删除接触边界最多的图片
       - 保证至少保留 min_images 张
       - 从剩余图片中均匀采样 max_images 张
    
    参数：
    - images: PIL Image 列表
    - min_images: 最少保留图片数量（默认 3）
    - max_images: 最多保留图片数量（默认 6）
    - threshold: 前景判断阈值，RGB 三通道总和 > threshold 为前景（默认 10）
    
    返回：过滤后的图片列表
    """
    logger = get_logger("stage_reconviagen")
    
    n = len(images)
    if n < min_images:
        return []
    
    if n <= max_images:
        return images
    
    # 计算每张图片的边界前景像素数
    boundary_scores = []
    for idx, img in enumerate(images):
        # 转为 RGB（如果是 RGBA）
        if img.mode == "RGBA":
            img_rgb = img.convert("RGB")
        else:
            img_rgb = img
        
        # 转为 numpy array
        arr = np.array(img_rgb)  # shape: (H, W, 3)
        
        # 前景检测：RGB 三通道总和 > threshold
        fg_mask = arr.sum(axis=2) > threshold  # shape: (H, W)
        
        # 边界前景像素数：四边的前景像素总和
        h, w = fg_mask.shape
        boundary_pixels = 0
        
        # 上边界
        boundary_pixels += fg_mask[0, :].sum()
        # 下边界
        boundary_pixels += fg_mask[-1, :].sum()
        # 左边界
        boundary_pixels += fg_mask[:, 0].sum()
        # 右边界
        boundary_pixels += fg_mask[:, -1].sum()
        
        boundary_scores.append((idx, int(boundary_pixels)))
    
    # 按边界像素数排序（升序：接触少的在前）
    boundary_scores.sort(key=lambda x: x[1])
    
    # 保留接触边界最少的图片
    # 如果删除接触最多的后剩余 >= max_images，则保留前 max_images 张（均匀采样）
    # 如果剩余 < max_images，则保留所有（但至少保留 min_images）
    
    # 策略：优先删除接触边界最多的图片，直到剩余 max_images 张
    # 保证至少保留 min_images 张
    keep_count = min(max(min_images, n), max_images)
    
    # 从接触最少的图片中选择
    selected_indices = [idx for idx, score in boundary_scores[:keep_count]]
    
    # 如果需要均匀采样（当保留的图片 > max_images 时）
    if len(selected_indices) > max_images:
        # 均匀采样
        sampled_positions = np.linspace(0, len(selected_indices) - 1, max_images, dtype=int)
        selected_indices = [selected_indices[i] for i in sampled_positions]
    
    # 保持原始顺序
    selected_indices.sort()
    filtered_images = [images[i] for i in selected_indices]
    
    logger.info("Filtered images: %d -> %d (boundary scores: %s)",
                n, len(filtered_images), 
                [f"{idx}:{score}" for idx, score in boundary_scores[:5]])
    
    return filtered_images


def run_reconviagen_for_object(
    obj_dir: str,
    device: str = "cuda",
    image_rel_path: str = "masked_image/sam_mask_sam2",
    output_subdir: str = "output_sr",
    **kwargs
) -> bool:
    """对单个对象运行 ReconViaGen，直接调用 reconviagen 代码
    
    输入:
    - obj_dir: 对象目录，需包含 selected_view/masked/ 子目录
    - device: 设备
    - **kwargs: 传递给 app_fine_no_frontend 的参数
    
    输出: 成功返回 True
    """
    logger = get_logger("stage_reconviagen")
    
    # 检查目录
    image_dir = os.path.join(obj_dir, image_rel_path)
    print(f"  [Object] Checking image dir: {image_dir}")
    if not os.path.isdir(image_dir):
        print(f"  [Object] ✗ No image directory at {image_rel_path}")
        logger.warning("Skip %s: no %s", obj_dir, image_rel_path)
        return False
    
    # 模型已在 GPU worker 启动时初始化，无需重复初始化
    # 导入 reconviagen 函数
    from app_fine_no_frontend import find_images, preprocess_images, generate_and_extract_glb_for_images
    
    # 查找图像
    print(f"  [Object] Finding images in {image_dir}")
    images_raw = find_images(image_dir)
    print(f"  [Object] Found {len(images_raw)} raw images")
    if len(images_raw) == 0:
        print(f"  [Object] ✗ No images found")
        logger.warning("Skip %s: no images found in %s", obj_dir, image_rel_path)
        return False
    
    # 过滤图片（<3 跳过，>6 降采样，排除边界接触）
    print(f"  [Object] Filtering images (min=3, max=6)...")
    images_filtered = filter_images_by_boundary_and_count(images_raw, min_images=3, max_images=6)
    print(f"  [Object] Filtered: {len(images_raw)} → {len(images_filtered)} images")
    if len(images_filtered) == 0:
        print(f"  [Object] ✗ Less than 3 images after filtering")
        logger.warning("Skip %s: <3 images after filtering (had %d raw) from %s",
                       obj_dir, len(images_raw), image_rel_path)
        return False
    
    print(f"  [Object] ✓ Processing with {len(images_filtered)} images")
    logger.info("Processing %s with %d images (filtered from %d raw)", 
                obj_dir, len(images_filtered), len(images_raw))
    
    # 预处理图片（与 app_fine_no_frontend.py 保持一致）
    images_proc = preprocess_images(images_filtered)
    
    # 输出目录
    out_dir = os.path.join(obj_dir, output_subdir)
    
    try:
        # 切换到 reconviagen-private 目录（因为可能有相对路径依赖）
        reconviagen_dir = os.path.join(os.path.dirname(__file__), "..", "..", "reconviagen-private")
        reconviagen_dir = os.path.abspath(reconviagen_dir)
        original_cwd = os.getcwd()
        os.chdir(reconviagen_dir)
        
        try:
            # 直接调用 reconviagen 的生成函数
            video_path, glb_path, ply_path = generate_and_extract_glb_for_images(
                image_files=images_proc,
                out_dir=out_dir,
                **kwargs
            )
            logger.info("Done %s: %s", obj_dir, glb_path)
            return True
        finally:
            # 恢复原始目录
            os.chdir(original_cwd)
    except Exception as e:
        logger.error("Failed %s: %s", obj_dir, str(e), exc_info=True)
        return False


def run_reconviagen_for_scene(
    scene_dir: str,
    device: str = "cuda",
    skip_existing: bool = True,
    image_rel_path: str = "masked_image/sam_mask_sam2",
    output_subdir: str = "output_sr",
    **kwargs
) -> None:
    """对 scene 下所有对象运行 ReconViaGen
    
    输入:
    - scene_dir: 场景目录（包含多个对象子目录）
    - skip_existing: 跳过已有 output_sr/sample.glb 的对象
    - **kwargs: 传递给 run_reconviagen_for_object 的参数
    """
    logger = get_logger("stage_reconviagen")
    print(f"\n[Scene] Processing scene: {scene_dir}")
    
    # 查找对象目录
    def find_obj_dirs(root: str, rel_path: str) -> List[str]:
        if not os.path.isdir(root):
            print(f"[Scene] ERROR: {root} is not a directory")
            return []
        # 检查是否本身是对象目录
        if os.path.isdir(os.path.join(root, rel_path)):
            print(f"[Scene] {root} is itself an object directory")
            return [root]
        # 查找子目录
        dirs = []
        subdirs = sorted(os.listdir(root))
        print(f"[Scene] Scanning {len(subdirs)} subdirectories in {root}")
        for name in subdirs:
            p = os.path.join(root, name)
            if os.path.isdir(p):
                masked_path = os.path.join(p, rel_path)
                if os.path.isdir(masked_path):
                    dirs.append(p)
                    print(f"[Scene] ✓ Found object with {rel_path}: {name}")
        print(f"[Scene] Found {len(dirs)} objects with {rel_path}")
        return dirs

    obj_dirs = find_obj_dirs(scene_dir, image_rel_path)
    logger.info("Scene %s: %d objects", scene_dir, len(obj_dirs))
    
    success = 0
    skipped = 0
    for idx, obj_dir in enumerate(obj_dirs, 1):
        print(f"\n[Scene] Processing object {idx}/{len(obj_dirs)}: {os.path.basename(obj_dir)}")
        if skip_existing and os.path.exists(os.path.join(obj_dir, output_subdir, "sample.glb")):
            print(f"[Scene] ⊘ Skipping (already exists): {os.path.basename(obj_dir)}")
            logger.info("Skip existing: %s", obj_dir)
            skipped += 1
            continue

        if run_reconviagen_for_object(
            obj_dir,
            device,
            image_rel_path=image_rel_path,
            output_subdir=output_subdir,
            **kwargs,
        ):
            success += 1
            print(f"[Scene] ✓ Success: {os.path.basename(obj_dir)}")
        else:
            print(f"[Scene] ✗ Failed: {os.path.basename(obj_dir)}")
    
    print(f"\n[Scene] Scene complete: {success} success, {skipped} skipped, {len(obj_dirs)-success-skipped} failed (total: {len(obj_dirs)})")
    logger.info("Scene %s done: %d/%d success", scene_dir, success, len(obj_dirs))
