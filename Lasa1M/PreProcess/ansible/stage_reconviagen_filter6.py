from __future__ import annotations

import os
import sys
from typing import List, Optional
import zlib

import numpy as np
from PIL import Image

from pipeline_utils import get_logger


# 全局标记，确保模型只加载一次
_MODELS_INITIALIZED = False


def _stable_crc32(text: str) -> int:
    """Return a stable unsigned 32-bit integer for the given text."""
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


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
    threshold: int = 10,
    strict_no_boundary: bool = False,
    sample_mode: str = "uniform",
    seed: Optional[int] = None,
) -> List[Image.Image]:
    """
    根据边界接触情况过滤图片，并按需求采样。
    
    参数：
    - images: PIL Image 列表
    - min_images: 最少保留图片数量
    - max_images: 最多保留图片数量
    - threshold: 前景判断阈值，RGB 三通道总和 > threshold 判为前景
    - strict_no_boundary: 仅保留完全不接触边界的图片
    - sample_mode: 超过 max_images 后的采样策略（uniform/random/first/head）
    - seed: 随机种子（仅在 random 模式下使用）
    """
    strict_no_boundary = False
    min_images = 1
    max_images = 9
    logger = get_logger("stage_reconviagen")
    
    n = len(images)
    if n < min_images:
        logger.warning("Skip filtering: %d images < min_images=%d", n, min_images)
        return []
    
    # 计算每张图片的边界前景像素数
    boundary_scores = []
    for idx, img in enumerate(images):
        img_rgb = img.convert("RGB") if img.mode == "RGBA" else img
        arr = np.array(img_rgb)
        fg_mask = arr.sum(axis=2) > threshold
        h, w = fg_mask.shape
        boundary_pixels = int(
            fg_mask[0, :].sum()
            + fg_mask[-1, :].sum()
            + fg_mask[:, 0].sum()
            + fg_mask[:, -1].sum()
        )
        boundary_scores.append((idx, boundary_pixels))
    
    boundary_scores_sorted = sorted(boundary_scores, key=lambda x: x[1])
    if strict_no_boundary:
        candidate_indices = [idx for idx, score in boundary_scores_sorted if score == 0]
        candidate_desc = "boundary-free"
    else:
        candidate_indices = [idx for idx, _ in boundary_scores_sorted]
        candidate_desc = "lowest-boundary"
    
    if len(candidate_indices) < min_images:
        logger.warning(
            "Insufficient %s images: %d < min_images=%d (total=%d)",
            candidate_desc,
            len(candidate_indices),
            min_images,
            n,
        )
        return []
    
    if len(candidate_indices) > max_images:
        mode = sample_mode.lower().strip()
        if mode == "random":
            rng = np.random.default_rng(seed)
            selected_indices = sorted(rng.choice(candidate_indices, size=max_images, replace=False))
        elif mode in ("first", "head"):
            selected_indices = candidate_indices[:max_images]
        else:
            sampled_positions = np.linspace(0, len(candidate_indices) - 1, max_images, dtype=int)
            selected_indices = [candidate_indices[i] for i in sampled_positions]
    else:
        selected_indices = candidate_indices
    
    selected_indices = sorted(selected_indices)
    filtered_images = [images[i] for i in selected_indices]
    
    logger.info(
        "Filtered images: %d -> %d (mode=%s, strict=%s, boundary scores head=%s)",
        n,
        len(filtered_images),
        sample_mode,
        strict_no_boundary,
        [f"{idx}:{score}" for idx, score in boundary_scores_sorted[:5]],
    )
    
    return filtered_images


def run_reconviagen_for_object(
    obj_dir: str,
    device: str = "cuda",
    image_rel_path: str = "masked_image/sam_mask_sam2",
    output_subdir: str = "output2",
    no_filter: bool = False,
    filter_min_images: int = 3,
    filter_max_images: int = 6,
    filter_threshold: int = 10,
    filter_strict_no_boundary: bool = False,
    filter_sample_mode: str = "uniform",
    filter_random_seed: Optional[int] = None,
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
    
    # 解析图像目录（支持相对路径与绝对路径）
    if os.path.isabs(str(image_rel_path)):
        image_dir = str(image_rel_path)
    else:
        image_dir = os.path.join(obj_dir, str(image_rel_path))
    print(f"  [Object] Checking image dir: {image_dir}")
    if not os.path.isdir(image_dir):
        print(f"  [Object] ✗ No masked_image/sam_mask_sam2 directory")
        logger.warning("Skip %s: no masked_image/sam_mask_sam2", obj_dir)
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
        logger.warning("Skip %s: no images found", obj_dir)
        return False
    
    if no_filter:
        images_used = images_raw
        print(f"  [Object] ✓ No filtering, using all {len(images_used)} images")
        logger.info("Processing %s with %d images (no_filter)", obj_dir, len(images_used))
    else:
        # 过滤图片（严格边界 / 随机采样等策略）
        print(
            "  [Object] Filtering images (min=%d, max=%d, strict_no_boundary=%s, mode=%s)..."
            % (filter_min_images, filter_max_images, filter_strict_no_boundary, filter_sample_mode)
        )
        sample_seed = None
        if filter_sample_mode.lower().strip() == "random":
            base_seed = filter_random_seed if filter_random_seed is not None else 0
            sample_seed = (base_seed + _stable_crc32(os.path.abspath(obj_dir))) % (2**32)
        images_filtered = filter_images_by_boundary_and_count(
            images_raw,
            min_images=filter_min_images,
            max_images=filter_max_images,
            threshold=filter_threshold,
            strict_no_boundary=filter_strict_no_boundary,
            sample_mode=filter_sample_mode,
            seed=sample_seed,
        )
        print(f"  [Object] Filtered: {len(images_raw)} → {len(images_filtered)} images")
        if len(images_filtered) < filter_min_images:
            print(f"  [Object] ✗ Less than {filter_min_images} images after filtering")
            logger.warning(
                "Skip %s: <%d images after filtering (had %d raw)",
                obj_dir,
                filter_min_images,
                len(images_raw),
            )
            return False
        images_used = images_filtered
        print(f"  [Object] ✓ Processing with {len(images_used)} images")
        logger.info("Processing %s with %d images (filtered from %d raw)", 
                    obj_dir, len(images_used), len(images_raw))
    
    # 预处理图片（与 app_fine_no_frontend.py 保持一致）
    images_proc = preprocess_images(images_used)
    
    # 输出目录
    out_dir = os.path.join(obj_dir, str(output_subdir))
    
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
    output_subdir: str = "output2",
    only_obj_ids: list | set | None = None,
    no_filter: bool = False,
    **kwargs
) -> None:
    """对 scene 下所有对象运行 ReconViaGen
    
    输入:
    - scene_dir: 场景目录（包含多个对象子目录）
    - skip_existing: 跳过已有 output/sample.glb 的对象
    - **kwargs: 传递给 run_reconviagen_for_object 的参数
    """
    logger = get_logger("stage_reconviagen")
    print(f"\n[Scene] Processing scene: {scene_dir}")
    output_subdir = "output2"
    
    # 查找对象目录
    def find_obj_dirs(root: str) -> List[str]:
        if not os.path.isdir(root):
            print(f"[Scene] ERROR: {root} is not a directory")
            return []
        # 检查是否本身是对象目录
        if os.path.isdir(os.path.join(root, "masked_image", "sam_mask_sam2")) or \
           (str(image_rel_path).strip() and os.path.isdir(os.path.join(root, str(image_rel_path)))):
            print(f"[Scene] {root} is itself an object directory")
            return [root]
        # 查找子目录
        dirs = []
        subdirs = sorted(os.listdir(root))
        print(f"[Scene] Scanning {len(subdirs)} subdirectories in {root}")
        for name in subdirs:
            p = os.path.join(root, name)
            if os.path.isdir(p):
                # 支持自定义相对路径
                masked_path = os.path.join(p, str(image_rel_path)) if not os.path.isabs(str(image_rel_path)) else str(image_rel_path)
                if os.path.isdir(masked_path):
                    dirs.append(p)
                    print(f"[Scene] ✓ Found object with masked_image/sam_mask_sam2: {name}")
        print(f"[Scene] Found {len(dirs)} objects with masked_image/sam_mask_sam2")
        # 可选过滤 only_obj_ids
        if only_obj_ids:
            only = {str(x).strip() for x in (only_obj_ids if isinstance(only_obj_ids, (list, set, tuple)) else [only_obj_ids]) if str(x).strip()}
            dirs = [d for d in dirs if os.path.basename(d) in only]
            print(f"[Scene] Filtered by only_obj_ids -> {len(dirs)} objects")
        return dirs
    
    obj_dirs = find_obj_dirs(scene_dir)
    logger.info("Scene %s: %d objects", scene_dir, len(obj_dirs))
    
    success = 0
    skipped = 0
    for idx, obj_dir in enumerate(obj_dirs, 1):
        print(f"\n[Scene] Processing object {idx}/{len(obj_dirs)}: {os.path.basename(obj_dir)}")
        if skip_existing and os.path.exists(os.path.join(obj_dir, str(output_subdir), "sample.glb")):
            print(f"[Scene] ⊘ Skipping (already exists): {os.path.basename(obj_dir)}")
            logger.info("Skip existing: %s", obj_dir)
            skipped += 1
            continue
        
        if run_reconviagen_for_object(
            obj_dir,
            device=device,
            image_rel_path=image_rel_path,
            output_subdir=output_subdir,
            no_filter=no_filter,
            **kwargs,
        ):
            success += 1
            print(f"[Scene] ✓ Success: {os.path.basename(obj_dir)}")
        else:
            print(f"[Scene] ✗ Failed: {os.path.basename(obj_dir)}")
    
    print(f"\n[Scene] Scene complete: {success} success, {skipped} skipped, {len(obj_dirs)-success-skipped} failed (total: {len(obj_dirs)})")
    logger.info("Scene %s done: %d/%d success", scene_dir, success, len(obj_dirs))
