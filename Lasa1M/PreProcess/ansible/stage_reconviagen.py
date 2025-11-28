from __future__ import annotations

import os
import sys
from typing import List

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



def run_reconviagen_for_object(
    obj_dir: str,
    device: str = "cuda",
    image_rel_path: str = "masked_image/sam_mask_sam2",
    output_subdir: str = "output",
    **kwargs
) -> bool:
    """对单个对象运行 ReconViaGen，直接调用 reconviagen 代码
    
    输入:
    - obj_dir: 对象目录，应包含 image_rel_path 指定的图像子目录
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
        print(f"  [Object] ✗ Image directory not found")
        logger.warning("Skip %s: image dir not found: %s", obj_dir, image_dir)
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
    
    # 不做任何筛选，全部使用
    images_used = images_raw
    print(f"  [Object] ✓ Using all {len(images_used)} images")
    logger.info("Processing %s with %d images (no filtering)", obj_dir, len(images_used))
    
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
    output_subdir: str = "output",
    only_obj_ids: list | set | None = None,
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
    
    # 查找对象目录
    def find_obj_dirs(root: str) -> List[str]:
        if not os.path.isdir(root):
            print(f"[Scene] ERROR: {root} is not a directory")
            return []
        dirs: List[str] = []
        # 若 root 本身是对象目录
        is_object = (
            os.path.isdir(os.path.join(root, "masked_image", "sam_mask_sam2")) or
            (str(image_rel_path).strip() and os.path.isdir(os.path.join(root, str(image_rel_path))))
        )
        if is_object:
            print(f"[Scene] {root} is itself an object directory")
            dirs = [root]
        else:
            # 查找子目录
            subdirs = sorted(os.listdir(root))
            print(f"[Scene] Scanning {len(subdirs)} subdirectories in {root}")
            for name in subdirs:
                p = os.path.join(root, name)
                if os.path.isdir(p):
                    # 支持自定义相对路径
                    masked_path = os.path.join(p, str(image_rel_path)) if not os.path.isabs(str(image_rel_path)) else str(image_rel_path)
                    if os.path.isdir(masked_path):
                        dirs.append(p)
                        print(f"[Scene] ✓ Found object with images at '{image_rel_path}': {name}")
        # 可选过滤 only_obj_ids（无论 root 是否为对象目录均生效）
        print(f"[Scene] Found {len(dirs)} objects with images at '{image_rel_path}' before filtering")
        if only_obj_ids:
            only = {str(x).strip() for x in (only_obj_ids if isinstance(only_obj_ids, (list, set, tuple)) else [only_obj_ids]) if str(x).strip()}
            before = len(dirs)
            dirs = [d for d in dirs if os.path.basename(d) in only]
            print(f"[Scene] Filtered by only_obj_ids -> {len(dirs)} objects (from {before})")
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
            **kwargs,
        ):
            success += 1
            print(f"[Scene] ✓ Success: {os.path.basename(obj_dir)}")
        else:
            print(f"[Scene] ✗ Failed: {os.path.basename(obj_dir)}")
    
    print(f"\n[Scene] Scene complete: {success} success, {skipped} skipped, {len(obj_dirs)-success-skipped} failed (total: {len(obj_dirs)})")
    logger.info("Scene %s done: %d/%d success", scene_dir, success, len(obj_dirs))

def main():
    pass
    # run_reconviagen_for_scene(
    #     scene_dir: str,
    #     device: str = "cuda",
    #     skip_existing: bool = True,
    #     image_rel_path: str = "masked_image/sam_mask_sam2",
    #     output_subdir: str = "output",
    #     only_obj_ids: list | set | None = None,
    #     **kwargs
    # )