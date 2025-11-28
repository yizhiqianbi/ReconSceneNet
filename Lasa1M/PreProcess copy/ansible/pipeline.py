"""
多 GPU 并行流水线：PCD -> PRIORS(mask) -> SAM 分割

按对象目录粒度并行：每块 GPU 运行一个子进程，串行处理分配到的对象列表。

依赖：
  - torch (用于检测 GPU 与 SAM 推理)
  - open3d, cv2, numpy

用法示例：
  python pipeline.py \
    --base_dir /root/autodl-tmp/hubin/ml-cubifyanything/data/organize_with_objid \
    --stages extract,pcd,priors,sam\
    --gpus 0,1 \
    --skip_existing
"""

from __future__ import annotations

import os
import sys
import argparse
import math
from typing import List
import multiprocessing as mp
import json

from pipeline_utils import get_logger
import subprocess
import warnings

# 本包内阶段实现
# 注意：避免在主进程中过早导入可能触发 CUDA 初始化的模块（如 stage_sam/torch）。
# 这些导入将被延迟到 worker 内，根据阶段按需导入。

def parse_args() -> argparse.Namespace:
    # 预解析 --config 以便将配置作为默认值，之后命令行可覆盖
    base = argparse.ArgumentParser(add_help=False)
    base.add_argument("--config", type=str, default=None, help="JSON 配置文件路径（命令行可覆盖配置）")
    config_args, remaining = base.parse_known_args()

    p = argparse.ArgumentParser(description="多GPU对象级分割流水线", parents=[base])
    p.add_argument("--base_dir", type=str, required=False,
                   default="/root/public_data/CA-1M/CA-1M-ORGANIZED-WITH-OBJID",
                   help="对象根目录")
    p.add_argument("--stages", type=str, default="raw_jpg",
                   help="sam")
    # 新增：解压与提取的数据源与参数
    p.add_argument("--tar_dir", type=str, default=None, help="包含 .tar/.tar.gz 的目录（unzip 阶段使用）")
    p.add_argument("--scenes_dir", type=str, default="/root/public_data/CA-1M/CA-1M-ORGANIZED-WITH-OBJID", help="scene 根目录（unzip 输出，extract 输入）")
    p.add_argument("--unzip_delete_tar", action="store_true", help="unzip 成功后删除源 tar")
    p.add_argument("--unzip_parallel", type=int, default=2, help="unzip 并发线程数")
    p.add_argument("--extract_workers", type=int, default=8, help="extract 阶段并发线程数")
    p.add_argument("--raw_jpg_workers", type=int, default=4, help="raw_jpg 阶段线程数")
    p.add_argument("--pcd_procs_per_gpu", type=int, default=1, help="PCD: 每块GPU并发进程数")
    p.add_argument("--gpus", type=str, default=None,
                   help="使用的GPU列表，如 0,1,2；默认使用全部可见GPU或CPU模式")
    p.add_argument("--obj_ids", type=str, default=None,
                   help="只处理这些对象ID（逗号分隔）；默认处理base_dir下全部")
    p.add_argument("--max_depth", type=float, default=10.0, help="PCD阶段最大深度(米)")
    p.add_argument("--priors_radius", type=int, default=2, help="先验投影mask圆半径(px)")
    p.add_argument("--priors_box_scale", type=float, default=1.0, help="ROI box缩放（1.0=不变）")
    p.add_argument("--skip_existing", action="store_true", help="跳过已存在输出")

    p.add_argument("--host_index", type=int, help="Current host's index in the inventory (0-indexed).")
    p.add_argument("--total_hosts", type=int, help="Total number of hosts in the inventory.")

    # CA-1M-Filter stage 参数（作为独立 stage: ca1m_filter）
    # ca1m_filter_scenes_dir
    p.add_argument("--ca1m_filter_scenes_dir", type=str, default=None,
                   help="CA-1M-Filter: 场景根目录")
    p.add_argument("--ca1m_filter_val_root", type=str, default=None,
                   help="CA-1M-Filter: 默认使用 --scenes_dir")
    p.add_argument("--ca1m_filter_out", type=str, default=None,
                   help="CA-1M-Filter: 输出 JSON 路径 (必填)")
    p.add_argument("--ca1m_filter_out_dir", type=str, default=None,
                   help="CA-1M-Filter: 每个 scene 的结果输出目录（并行模式推荐）")
    p.add_argument("--ca1m_filter_ram_ckpt", type=str, default=None,
                   help="CA-1M-Filter: RAM++ checkpoint 路径")
    p.add_argument("--ca1m_filter_gdino_cfg", type=str, default=None,
                   help="CA-1M-Filter: GroundingDINO 配置文件路径")
    p.add_argument("--ca1m_filter_gdino_weights", type=str, default=None,
                   help="CA-1M-Filter: GroundingDINO 权重路径")
    p.add_argument("--ca1m_filter_sample_ratio", type=int, default=10,
                   help="CA-1M-Filter: 采样比（约 1/N 采样）")
    p.add_argument("--ca1m_filter_max_per_image", type=int, default=1,
                   help="CA-1M-Filter: 每图最多保留的预测框数量")
    p.add_argument("--ca1m_filter_gdino_box_thr", type=float, default=0.35,
                   help="CA-1M-Filter: GroundingDINO box 阈值")
    p.add_argument("--ca1m_filter_gdino_text_thr", type=float, default=0.25,
                   help="CA-1M-Filter: GroundingDINO 文本阈值")
    p.add_argument("--ca1m_filter_iou_thr", type=float, default=0.0,
                   help="CA-1M-Filter: IoU 最小阈值")
    p.add_argument("--ca1m_filter_log_every", type=int, default=50,
                   help="CA-1M-Filter: 进度日志间隔")
    p.add_argument("--ca1m_filter_debug_samples", type=int, default=5,
                   help="CA-1M-Filter: 保存可视化的样本数量")
    p.add_argument("--ca1m_filter_vis_dir", type=str, default="",
                   help="CA-1M-Filter: 可视化输出目录（可选）")
    p.add_argument("--ca1m_filter_exclude_cats", type=str, default="wall,floor,ceiling,ground,roof",
                   help="CA-1M-Filter: 需要从GT中排除的类别（逗号分隔，不区分大小写）")
    # 额外：每块 GPU 同时开的进程数（提升并行度以吃满显存/吞吐）
    p.add_argument("--ca1m_filter_procs_per_gpu", type=int, default=1,
                   help="CA-1M-Filter: 每块GPU开启的并发进程数（>=1）")

    p.add_argument("--extract_from", type=str, default=None,
                   help="CA-1M-Filter: 提取的场景根目录")
    p.add_argument("--extract_to", type=str, default=None,
                   help="CA-1M-Filter: 提取的场景输出目录")

    # VLM 评估阶段参数（stage: vlm）
    p.add_argument("--vlm_scenes_dir", type=str, default=None,
                   help="VLM: 场景根目录（默认使用 --extract_to 若为空则回退 --base_dir）")
    p.add_argument("--vlm_model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct",
                   help="VLM: 模型标识")
    p.add_argument("--vlm_device", type=str, default="cuda",
                   help="VLM: 推理设备 cuda/cpu")
    p.add_argument("--vlm_out_dir_name", type=str, default="vlm_eval",
                   help="VLM: 每个对象目录内的输出子目录名")
    # 移除 max_new_tokens，保持接口简洁
    p.add_argument("--vlm_prompt_file", type=str, default=None,
                   help="VLM: 自定义提示词文件路径（可选）")
    p.add_argument("--vlm_mask_source", type=str, default="d_818_geo_fused_masks",
                   help="VLM: 遮罩来源目录名（如 sam_mask/sam_mask_sam2/d_818_geo_fused_masks）")
    p.add_argument("--vlm_max_images", type=int, default=0,
                   help="VLM: 每个对象最多评估的图像数量（<=0 不限制）")
    
    # VLM 硬装过滤阶段参数（stage: vlm_fixture）
    p.add_argument("--vlm_fixture_scenes_dir", type=str, default=None,
                   help="VLM Fixture: 场景根目录（默认使用 --vlm_scenes_dir 或 --extract_to 或 --base_dir）")
    p.add_argument("--vlm_fixture_model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct",
                   help="VLM Fixture: 模型标识")
    p.add_argument("--vlm_fixture_device", type=str, default="cuda",
                   help="VLM Fixture: 推理设备 cuda/cpu")
    p.add_argument("--vlm_fixture_out_dir_name", type=str, default="vlm_eval",
                   help="VLM Fixture: 源输出子目录名（包含 masked_image）")
    p.add_argument("--vlm_fixture_prompt_file", type=str, default=None,
                   help="VLM Fixture: 自定义提示词文件路径（可选）")
    p.add_argument("--vlm_fixture_src_subdir", type=str, default="masked_image",
                   help="VLM Fixture: 源子目录（在 out_dir_name 下）")
    p.add_argument("--vlm_fixture_dest_subdir", type=str, default="masked_image_nofix",
                   help="VLM Fixture: 结果子目录（在 out_dir_name 下）")
    p.add_argument("--vlm_fixture_max_images", type=int, default=0,
                   help="VLM Fixture: 每个对象最多评估的图像数量（<=0 不限制）")
    

    # SAM 阶段可配置参数
    p.add_argument("--sam_scenes_dir", type=str, default=None,
                   help="SAM: 场景根目录（默认使用 --base_dir）")
    p.add_argument("--sam_out_dir_name", type=str, default="sam_mask",
                   help="SAM: 每个对象目录内的输出子目录名")

    # get_view 过滤阶段参数
    p.add_argument("--gv_scenes_dir", type=str, default=None,
                   help="GetView: 场景根目录（默认使用 --extract_to 或 --base_dir）")
    p.add_argument("--gv_mask_source", type=str, default="sam_mask_sam2",
                   help="GetView: 遮罩来源子目录名（位于 masked_image 下）")
    p.add_argument("--gv_min_coverage", type=float, default=0.4,
                   help="GetView: 最小覆盖率阈值(%)，<= 则删除")
    p.add_argument("--gv_max_coverage", type=float, default=70.0,
                   help="GetView: 最大覆盖率阈值(%)，>= 则删除")
    p.add_argument("--gv_max_edge_pixels", type=int, default=20,
                   help="GetView: 边界前景像素数阈值，> 则删除")
    p.add_argument("--gv_single_component_only", type=bool, default=True,
                   help="GetView: 是否仅保留单连通前景区域")
    p.add_argument("--gv_max_images_after", type=int, default=10,
                   help="GetView: 过滤后最多保留的图像数量（均匀下采样）")
    p.add_argument("--gv_rebuild_masked", type=bool, default=False,
                   help="GetView: 在过滤前是否根据 raw_jpg 与 <mask_source> 重建 masked_image/<mask_source>")

    # ReconViaGen 阶段参数
    p.add_argument("--reconviagen_scenes_dir", type=str, default=None,
                   help="ReconViaGen: 场景根目录（默认使用 --extract_to 或 --base_dir）")
    p.add_argument("--reconviagen_seed", type=int, default=0,
                   help="ReconViaGen: 随机种子")
    p.add_argument("--reconviagen_ss_guidance_strength", type=float, default=7.5,
                   help="ReconViaGen: Stage 1 guidance strength")
    p.add_argument("--reconviagen_ss_sampling_steps", type=int, default=30,
                   help="ReconViaGen: Stage 1 sampling steps")
    p.add_argument("--reconviagen_slat_guidance_strength", type=float, default=3.0,
                   help="ReconViaGen: Stage 2 guidance strength")
    p.add_argument("--reconviagen_slat_sampling_steps", type=int, default=12,
                   help="ReconViaGen: Stage 2 sampling steps")
    p.add_argument("--reconviagen_multiimage_algo", type=str, default="multidiffusion",
                   help="ReconViaGen: 多图算法 (stochastic/multidiffusion)")
    p.add_argument("--reconviagen_refine", type=str, default="No",
                   help="ReconViaGen: 是否精化 (Yes/No) - 默认 No 以节省显存")
    p.add_argument("--reconviagen_registration_num_frames", type=int, default=30,
                   help="ReconViaGen: 配准帧数")
    p.add_argument("--reconviagen_trellis_stage1_lr", type=float, default=1e-1,
                   help="ReconViaGen: Trellis stage 1 learning rate")
    p.add_argument("--reconviagen_trellis_stage1_start_t", type=float, default=0.6,
                   help="ReconViaGen: Trellis stage 1 start t")
    p.add_argument("--reconviagen_trellis_stage2_lr", type=float, default=1e-1,
                   help="ReconViaGen: Trellis stage 2 learning rate")
    p.add_argument("--reconviagen_trellis_stage2_start_t", type=float, default=0.6,
                   help="ReconViaGen: Trellis stage 2 start t")
    p.add_argument("--reconviagen_mesh_simplify", type=float, default=0.95,
                   help="ReconViaGen: Mesh simplification ratio")
    p.add_argument("--reconviagen_texture_size", type=int, default=1024,
                   help="ReconViaGen: Texture size")
    p.add_argument("--reconviagen_save_gaussian", action="store_true",
                   help="ReconViaGen: 是否保存 Gaussian PLY 文件")

    # 若提供 config，先载入并设置为默认值
    if config_args.config is not None:
        try:
            with open(config_args.config, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            # 仅保留已定义参数的键
            known = {a.dest for a in p._actions if a.dest is not None}
            cfg_defaults = {k: v for k, v in cfg.items() if k in known}
            if len(cfg_defaults) > 0:
                p.set_defaults(**cfg_defaults)
        except Exception:
            pass

    return p.parse_args(remaining)


def split_chunks(xs: List[str], n: int) -> List[List[str]]:
    if n <= 1:
        return [xs]
    L = len(xs)
    sz = int(math.ceil(L / float(n)))
    return [xs[i:i+sz] for i in range(0, L, sz)]


def detect_gpus_safely() -> List[int]:
    """在不触发 PyTorch CUDA 初始化警告的前提下检测可用 GPU。
    优先用 nvidia-smi 探活，只有在 nvidia-smi 成功时才调用 torch.cuda.device_count()。
    """
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() == "":
        return []
    try:
        res = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            return []
    except FileNotFoundError:
        return []

    # 到这里基本可以认为驱动/设备存在，再调用 device_count
    try:
        import torch as _torch  # 局部导入，避免主进程全局 CUDA 初始化
        n = _torch.cuda.device_count()
        return list(range(n)) if n and n > 0 else []
    except Exception:
        return []


def sam_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    logger = get_logger("sam_worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "sam"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_sam import run_sam_for_scene as _run_sam_for_scene
    except Exception as e:
        logger.error("failed to import run_sam_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("sam scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_sam_for_scene(
                scene_dir=scene_path,
                out_dir_name=str(getattr(args, "sam_out_dir_name", "sam_mask")),
                device="cuda",
            )
            logger.info("sam scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("sam scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def sam2_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    logger = get_logger("sam2_worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "sam2"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_sam2 import run_sam2_for_scene as _run_sam2_for_scene
    except Exception as e:
        logger.error("failed to import run_sam2_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("sam2 scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_sam2_for_scene(
                scene_dir=scene_path,
                out_dir_name=str(getattr(args, "sam_out_dir_name", "sam_mask")),
                device="cuda",
            )
            logger.info("sam2 scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("sam2 scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def pcd_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str) -> None:
    logger = get_logger("pcd_worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "pcd"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_pcd import run_pcd_for_scene as _run_pcd_for_scene
    except Exception as e:
        logger.error("failed to import run_pcd_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("pcd scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_pcd_for_scene(scene_path)
            logger.info("pcd scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("pcd scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def ca1m_filter_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    logger = get_logger("ca1m_filter_worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "ca1m_filter"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_filter_process import run_filter_for_scene as _run_filter_for_scene
    except Exception as e:
        logger.error("failed to import run_filter_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("filter scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_filter_for_scene(
                scene_dir=scene_path,
                # out_dir=args.ca1m_filter_out_dir,
                ram_ckpt=args.ca1m_filter_ram_ckpt,
                gdino_cfg=args.ca1m_filter_gdino_cfg,
                gdino_weights=args.ca1m_filter_gdino_weights,
                sample_ratio=int(args.ca1m_filter_sample_ratio),
                max_per_image=int(args.ca1m_filter_max_per_image),
                gdino_box_thr=float(args.ca1m_filter_gdino_box_thr),
                gdino_text_thr=float(args.ca1m_filter_gdino_text_thr),
                iou_thr=float(args.ca1m_filter_iou_thr),
                log_every=int(args.ca1m_filter_log_every),
                debug_samples=int(args.ca1m_filter_debug_samples),
                vis_dir=args.ca1m_filter_vis_dir,
                exclude_cats=args.ca1m_filter_exclude_cats,
                gpu_idx=gpu_idx,
            )
            logger.info("filter scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("filter scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def vlm_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace, prompt_text: str) -> None:
    logger = get_logger("vlm_worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "vlm"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_vlm import run_vlm_for_scene as _run_vlm_for_scene
    except Exception as e:
        logger.error("failed to import run_vlm_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("vlm scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_vlm_for_scene(
                scene_dir=scene_path,
                out_dir_name=str(args.vlm_out_dir_name),
                device=str(args.vlm_device),
                model_id=str(args.vlm_model_id),
                prompt_text=prompt_text,
                mask_source=str(getattr(args, "vlm_mask_source", "d_818_geo_fused_masks")),
                max_images_per_object=int(getattr(args, "vlm_max_images", 0)),
            )
            logger.info("vlm scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("vlm scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def vlm_fixture_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace, prompt_text: str) -> None:
    logger = get_logger("vlm_fixture_worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "vlm_fixture"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_vlm_fixture import run_vlm_fixture_for_scene as _run_vlm_fixture_for_scene
    except Exception as e:
        logger.error("failed to import run_vlm_fixture_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("vlm_fixture scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_vlm_fixture_for_scene(
                scene_dir=scene_path,
                out_dir_name=str(getattr(args, "vlm_fixture_out_dir_name", "vlm_eval")),
                device=str(getattr(args, "vlm_fixture_device", "cuda")),
                model_id=str(getattr(args, "vlm_fixture_model_id", "Qwen/Qwen2.5-VL-7B-Instruct")),
                prompt_text=prompt_text,
                src_subdir=str(getattr(args, "vlm_fixture_src_subdir", "masked_image")),
                dst_subdir=str(getattr(args, "vlm_fixture_dest_subdir", "masked_image_nofix")),
                max_images_per_object=int(getattr(args, "vlm_fixture_max_images", 0)),
            )
            logger.info("vlm_fixture scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("vlm_fixture scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def reconviagen_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    logger = get_logger("reconviagen_worker")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "reconviagen"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_reconviagen import run_reconviagen_for_scene as _run_reconviagen_for_scene
        from stage_reconviagen import init_reconviagen_models_once
    except Exception as e:
        logger.error("failed to import run_reconviagen_for_scene: %s", str(e), extra=extra)
        return

    # 在 worker 启动时初始化模型一次（而不是每个对象都初始化）
    logger.info("Initializing ReconViaGen models for GPU worker %s", str(gpu_idx), extra=extra)
    try:
        init_reconviagen_models_once(device="cuda")
        logger.info("ReconViaGen models loaded successfully on GPU %s", str(gpu_idx), extra=extra)
    except Exception as e:
        logger.error("Failed to initialize ReconViaGen models: %s", str(e), extra=extra)
        return

    # 准备 kwargs（从 args 中提取 reconviagen_ 开头的参数）
    reconviagen_kwargs = {
        "seed": int(getattr(args, "reconviagen_seed", 0)),
        "ss_guidance_strength": float(getattr(args, "reconviagen_ss_guidance_strength", 7.5)),
        "ss_sampling_steps": int(getattr(args, "reconviagen_ss_sampling_steps", 30)),
        "slat_guidance_strength": float(getattr(args, "reconviagen_slat_guidance_strength", 3.0)),
        "slat_sampling_steps": int(getattr(args, "reconviagen_slat_sampling_steps", 12)),
        "multiimage_algo": str(getattr(args, "reconviagen_multiimage_algo", "multidiffusion")),
        "refine": str(getattr(args, "reconviagen_refine", "Yes")),
        "registration_num_frames": int(getattr(args, "reconviagen_registration_num_frames", 30)),
        "trellis_stage1_lr": float(getattr(args, "reconviagen_trellis_stage1_lr", 1e-1)),
        "trellis_stage1_start_t": float(getattr(args, "reconviagen_trellis_stage1_start_t", 0.6)),
        "trellis_stage2_lr": float(getattr(args, "reconviagen_trellis_stage2_lr", 1e-1)),
        "trellis_stage2_start_t": float(getattr(args, "reconviagen_trellis_stage2_start_t", 0.6)),
        "mesh_simplify": float(getattr(args, "reconviagen_mesh_simplify", 0.95)),
        "texture_size": int(getattr(args, "reconviagen_texture_size", 1024)),
        "save_gaussian": bool(getattr(args, "reconviagen_save_gaussian", False)),
    }

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("reconviagen scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_reconviagen_for_scene(
                scene_dir=scene_path,
                device="cuda",
                skip_existing=bool(getattr(args, "skip_existing", True)),
                **reconviagen_kwargs
            )
            logger.info("reconviagen scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("reconviagen scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})

def main() -> None:
    args = parse_args()
    logger = get_logger("pipeline")
    logger.info("pipeline start")
    mp.set_start_method("spawn", force=True)
    # 解析 stages，供后续阶段判断使用
    stages = [s.strip() for s in args.stages.split(',') if s.strip()]
    logger.warning(stages)

    if "ca1m_filter" in stages:
        try:
            # 并行模式：按 scene 分片并在多 GPU 上并行（不强制 out_dir）
            # 获取所有场景目录
            all_scenes = [d for d in os.listdir(args.ca1m_filter_scenes_dir) if os.path.isdir(os.path.join(args.ca1m_filter_scenes_dir, d))]
            # 过滤掉 .tar 之类的文件
            all_scenes = [d for d in all_scenes if not d.endswith(".tar")]
            all_scenes.sort()
            
            # 多主机分片逻辑：将所有场景按主机数量进行轮询分配
            # 例如：有3台主机，场景[0,1,2,3,4,5,6,7,8]
            # 主机0处理：[0,3,6] (索引0开始，步长3)
            # 主机1处理：[1,4,7] (索引1开始，步长3)  
            # 主机2处理：[2,5,8] (索引2开始，步长3)
            if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
            else:
                host_scenes = all_scenes
            logger.info("CA1M Filter host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))



            # GPU 列表（允许 --gpus 覆盖，否则自动检测）
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_filter = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_filter = detect_gpus_safely()

            if len(gpus_for_filter) > 0:
                procs_per_gpu = max(1, int(getattr(args, "ca1m_filter_procs_per_gpu", 1)))
                total_workers = max(1, len(gpus_for_filter) * procs_per_gpu)
                # 将场景列表按总进程数切片，实现更细粒度的负载均衡
                worker_chunks = split_chunks(host_scenes, total_workers)
                logger.info(
                    "CA1M Filter parallel on GPUs=%s procs_per_gpu=%d total_workers=%d",
                    ",".join([str(x) for x in gpus_for_filter]), int(procs_per_gpu), int(total_workers)
                )

                procs_fltr: List[mp.Process] = []
                for wi in range(total_workers):
                    gpu_idx = gpus_for_filter[wi % len(gpus_for_filter)]
                    subset = worker_chunks[wi] if wi < len(worker_chunks) else []
                    if len(subset) == 0:
                        continue
                    p = mp.Process(target=ca1m_filter_gpu_worker,
                                   args=(gpu_idx, subset, args.ca1m_filter_scenes_dir or args.scenes_dir, args))
                    p.start()
                    procs_fltr.append(p)

                for p in procs_fltr:
                    p.join()

                logger.info(
                    "CA1M Filter Stage completed across %d GPUs with %d workers",
                    int(len(gpus_for_filter)), int(len(procs_fltr))
                )
                
        except Exception as e:
            logger.warning("ca1m_filter stage failed: %s", str(e))
    # 在主进程统一处理 unzip 与 extract（避免多次重复）
    if "unzip" in stages:
        if not args.tar_dir or not args.scenes_dir:
            logger.warning("unzip skipped due to missing tar_dir/scenes_dir")
        else:
            try:
                from stage_unzip import run_unzip_all as _run_unzip_all
                _run_unzip_all(args.tar_dir, args.scenes_dir, delete_tar_after=bool(args.unzip_delete_tar), max_parallel=int(args.unzip_parallel))
            except Exception as e:
                logger.warning("unzip failed: %s", str(e))

    if "extract" in stages:
        print("extract now")
        # Prefer explicit extract_from/extract_to, and shard scenes by host to avoid duplication across machines
        if not args.extract_from or not args.extract_to:
            logger.warning("extract skipped due to missing extract_from/extract_to")
        else:
            try:
                from stage_extract import run_extract_all as _run_extract_all
                try:
                    all_scenes = [d for d in os.listdir(args.extract_from)
                                  if os.path.isdir(os.path.join(args.extract_from, d)) and not d.endswith(".tar")]
                except Exception:
                    all_scenes = []
                all_scenes.sort()
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                else:
                    host_scenes = all_scenes
                _run_extract_all(args.extract_from, args.extract_to, scenes=host_scenes,
                                 workers=max(1, int(getattr(args, "extract_workers", 8))))
            except Exception as e:
                logger.warning("extract failed: %s", str(e))

    if "raw_jpg" in stages:
        logger.info("RAW_JPG Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                    args.extract_to, args.host_index, args.total_hosts)
        from stage_rawjpg import run_rawjpg_for_scenes_sharded as _run_rawjpg_for_scenes_sharded
        ok = _run_rawjpg_for_scenes_sharded(
            args.extract_to,
            int(args.host_index) if args.host_index is not None else 0,
            int(args.total_hosts) if args.total_hosts is not None else 1,
            max_workers=max(1, int(args.raw_jpg_workers)),
            skip_existing=bool(args.skip_existing),
        )
        if not ok:
            logger.warning("raw_jpg stage finished with no successful scenes")
        else:
            logger.info("raw_jpg stage completed successfully")

    if "pcd" in stages:
        try:
            logger.info("PCD Stage starting: base_dir=%s host_index=%s total_hosts=%s", 
                       args.extract_to, args.host_index, args.total_hosts)

            # 计算当前主机负责的场景子集

            # 在提取后的对象目录结构下运行 PCD：场景位于 extract_to 下
            all_scenes = [d for d in os.listdir(args.extract_to) if os.path.isdir(os.path.join(args.extract_to, d))]
            all_scenes.sort()
            if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
            else:
                host_scenes = all_scenes
            logger.info("PCD host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))


            # GPU 列表（允许 --gpus 覆盖，否则自动检测）
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_pcd = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_pcd = detect_gpus_safely()

            if len(gpus_for_pcd) > 0:
                procs_per_gpu = max(1, int(getattr(args, "pcd_procs_per_gpu", 1)))
                total_workers = max(1, len(gpus_for_pcd) * procs_per_gpu)
                chunks_for_pcd = split_chunks(host_scenes, total_workers)
                logger.info(
                    "PCD parallel on GPUs=%s procs_per_gpu=%d total_workers=%d",
                    ",".join([str(x) for x in gpus_for_pcd]), int(procs_per_gpu), int(total_workers)
                )
                procs_pcd: List[mp.Process] = []
                for i in range(total_workers):
                    gpu_idx = gpus_for_pcd[i % len(gpus_for_pcd)]
                    subset = chunks_for_pcd[i] if i < len(chunks_for_pcd) else []
                    p = mp.Process(target=pcd_gpu_worker, args=(gpu_idx, subset, args.extract_to))
                    p.start()
                    procs_pcd.append(p)
                for p in procs_pcd:
                    p.join()
                logger.info("PCD Stage completed across %d workers on %d GPUs", int(len(procs_pcd)), int(len(gpus_for_pcd)))

        except Exception as e:
            logger.error("pcd stage import/exec failed: %s", str(e), extra={"stage": "pcd"})

    # priors 已在 Preprocess_PCD 的流程中生成，若显式包含则提示并跳过
    # if "priors" in stages:
    #     logger.info("priors are generated during pcd; skipping explicit priors stage")
    if "sam" in stages:
        try:
            logger.info("SAM Stage starting: base_dir=%s host_index=%s total_hosts=%s", 
                       args.base_dir, args.host_index, args.total_hosts)

            # 计算当前主机负责的场景子集
            try:
                scenes_root = args.sam_scenes_dir or args.base_dir
                all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                all_scenes.sort()
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                else:
                    host_scenes = all_scenes
                logger.info("SAM host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))
            except Exception as e:
                logger.error("list scenes failed: %s", str(e), extra={"stage": "sam"})
                host_scenes = []

            # GPU 列表（允许 --gpus 覆盖，否则自动检测）
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_sam = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_sam = detect_gpus_safely()

            if len(gpus_for_sam) > 0:
                # 多 GPU 并行处理 SAM（按场景分片）
                chunks_for_sam = split_chunks(host_scenes, len(gpus_for_sam))
                logger.info("SAM parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_sam]))
                procs_sam: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_sam):
                    subset = chunks_for_sam[i] if i < len(chunks_for_sam) else []
                    p = mp.Process(target=sam_gpu_worker, args=(gpu_idx, subset, scenes_root, args))
                    p.start()
                    procs_sam.append(p)
                for p in procs_sam:
                    p.join()
                logger.info("SAM Stage completed across %d GPUs", int(len(gpus_for_sam)))
            else:
                # 无 GPU 可用，回退 CPU 串行
                logger.warning("No GPUs detected for SAM; falling back to CPU serial execution")
                try:
                    from stage_sam import run_sam_for_scene as _run_sam_for_scene
                except Exception as e:
                    logger.error("sam stage import failed: %s", str(e), extra={"stage": "sam"})
                    raise
                for scene in host_scenes:
                    scene_path = os.path.join(scenes_root, scene)
                    try:
                        _run_sam_for_scene(
                            scene_dir=scene_path,
                            out_dir_name=str(getattr(args, "sam_out_dir_name", "sam_mask")),
                            device="cpu",
                        )
                    except Exception as e:
                        logger.warning("sam cpu scene error: %s err=%s", scene_path, str(e), extra={"stage": "sam", "scene": scene})
        except Exception as e:
            logger.error("sam stage failed: %s", str(e), extra={"stage": "sam"})

    if "sam2" in stages or "gsam" in stages:
        try:
            logger.info("SAM2 Stage starting: base_dir=%s host_index=%s total_hosts=%s", 
                       args.base_dir, args.host_index, args.total_hosts)

            # Scenes
            try:
                scenes_root = args.sam_scenes_dir or args.base_dir
                all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                all_scenes.sort()
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                else:
                    host_scenes = all_scenes
                logger.info("SAM2 host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))
            except Exception as e:
                logger.error("list scenes failed: %s", str(e), extra={"stage": "sam2"})
                host_scenes = []

            # GPUs
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_sam2 = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_sam2 = detect_gpus_safely()

            if len(gpus_for_sam2) > 0:
                chunks_for_sam2 = split_chunks(host_scenes, len(gpus_for_sam2))
                logger.info("SAM2 parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_sam2]))
                procs_sam2: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_sam2):
                    subset = chunks_for_sam2[i] if i < len(chunks_for_sam2) else []
                    p = mp.Process(target=sam2_gpu_worker, args=(gpu_idx, subset, scenes_root, args))
                    p.start()
                    procs_sam2.append(p)
                for p in procs_sam2:
                    p.join()
                logger.info("SAM2 Stage completed across %d GPUs", int(len(gpus_for_sam2)))
            else:
                logger.warning("No GPUs detected for SAM2; falling back to CPU serial execution")
                try:
                    from stage_sam2 import run_sam2_for_scene as _run_sam2_for_scene
                except Exception as e:
                    logger.error("sam2 stage import failed: %s", str(e), extra={"stage": "sam2"})
                    raise
                for scene in host_scenes:
                    scene_path = os.path.join(scenes_root, scene)
                    try:
                        _run_sam2_for_scene(
                            scene_dir=scene_path,
                            out_dir_name=str(getattr(args, "sam_out_dir_name", "sam_mask")),
                            device="cpu",
                        )
                    except Exception as e:
                        logger.warning("sam2 cpu scene error: %s err=%s", scene_path, str(e), extra={"stage": "sam2", "scene": scene})
        except Exception as e:
            logger.error("sam2 stage failed: %s", str(e), extra={"stage": "sam2"})

    if "vlm" in stages:
        try:
            logger.info("VLM Stage starting: vlm_scenes_dir=%s host_index=%s total_hosts=%s",
                        args.vlm_scenes_dir, args.host_index, args.total_hosts)

            # 读取 prompt 文本（可选）
            prompt_text = None
            if args.vlm_prompt_file is not None and len(str(args.vlm_prompt_file).strip()) > 0:
                try:
                    with open(str(args.vlm_prompt_file), "r", encoding="utf-8") as f:
                        prompt_text = f.read()
                except Exception as e:
                    logger.warning("read vlm_prompt_file failed: %s", str(e))

            # 场景根目录优先级：--vlm_scenes_dir > --extract_to > --base_dir
            scenes_root = args.vlm_scenes_dir or args.extract_to or args.base_dir

            # 计算当前主机负责的场景子集
            try:
                all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                all_scenes.sort()
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                else:
                    host_scenes = all_scenes
                logger.info("VLM host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))
            except Exception as e:
                logger.error("list scenes failed: %s", str(e), extra={"stage": "vlm"})
                host_scenes = []

            # GPU 列表（允许 --gpus 覆盖，否则自动检测）
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_vlm = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_vlm = detect_gpus_safely()

            if len(gpus_for_vlm) > 0:
                chunks_for_vlm = split_chunks(host_scenes, len(gpus_for_vlm))
                logger.info("VLM parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_vlm]))
                procs_vlm: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_vlm):
                    subset = chunks_for_vlm[i] if i < len(chunks_for_vlm) else []
                    p = mp.Process(target=vlm_gpu_worker, args=(gpu_idx, subset, scenes_root, args, prompt_text))
                    p.start()
                    procs_vlm.append(p)
                for p in procs_vlm:
                    p.join()
                logger.info("VLM Stage completed across %d GPUs", int(len(gpus_for_vlm)))
            else:
                logger.warning("No GPUs detected for VLM; falling back to CPU serial execution")
                try:
                    from stage_vlm import run_vlm_for_scene as _run_vlm_for_scene
                except Exception as e:
                    logger.error("vlm stage import failed: %s", str(e), extra={"stage": "vlm"})
                    raise
                for scene in host_scenes:
                    scene_path = os.path.join(scenes_root, scene)
                    try:
                        _run_vlm_for_scene(
                            scene_dir=scene_path,
                            out_dir_name=str(args.vlm_out_dir_name),
                            device="cpu",
                            model_id=str(args.vlm_model_id),
                            prompt_text=prompt_text,
                            mask_source=str(getattr(args, "vlm_mask_source", "d_818_geo_fused_masks")),
                            max_images_per_object=int(getattr(args, "vlm_max_images", 0)),
                        )
                    except Exception as e:
                        logger.warning("vlm cpu scene error: %s err=%s", scene_path, str(e), extra={"stage": "vlm", "scene": scene})
        except Exception as e:
            logger.error("vlm stage failed: %s", str(e), extra={"stage": "vlm"})

    if "vlm_fixture" in stages:
        try:
            logger.info(
                "VLM Fixture Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                getattr(args, "vlm_fixture_scenes_dir", None), args.host_index, args.total_hosts,
            )

            # 读取 fixture prompt（可选）
            fixture_prompt = None
            if args.vlm_fixture_prompt_file is not None and len(str(args.vlm_fixture_prompt_file).strip()) > 0:
                try:
                    with open(str(args.vlm_fixture_prompt_file), "r", encoding="utf-8") as f:
                        fixture_prompt = f.read()
                except Exception as e:
                    logger.warning("read vlm_fixture_prompt_file failed: %s", str(e))

            # 场景根目录优先级：--vlm_fixture_scenes_dir > --vlm_scenes_dir > --extract_to > --base_dir
            scenes_root = (
                args.vlm_fixture_scenes_dir
                or args.vlm_scenes_dir
                or args.extract_to
                or args.base_dir
            )

            # 计算当前主机负责的场景子集
            try:
                all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                all_scenes.sort()
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                else:
                    host_scenes = all_scenes
                logger.info("VLM Fixture host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))
            except Exception as e:
                logger.error("list scenes failed: %s", str(e), extra={"stage": "vlm_fixture"})
                host_scenes = []

            # GPU 列表
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_vlmfx = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_vlmfx = detect_gpus_safely()

            if len(gpus_for_vlmfx) > 0:
                chunks_for_vlmfx = split_chunks(host_scenes, len(gpus_for_vlmfx))
                logger.info("VLM Fixture parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_vlmfx]))
                procs_vlmfx: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_vlmfx):
                    subset = chunks_for_vlmfx[i] if i < len(chunks_for_vlmfx) else []
                    p = mp.Process(target=vlm_fixture_gpu_worker, args=(gpu_idx, subset, scenes_root, args, fixture_prompt))
                    p.start()
                    procs_vlmfx.append(p)
                for p in procs_vlmfx:
                    p.join()
                logger.info("VLM Fixture Stage completed across %d GPUs", int(len(gpus_for_vlmfx)))
            else:
                logger.warning("No GPUs detected for VLM Fixture; falling back to CPU serial execution")
                try:
                    from stage_vlm_fixture import run_vlm_fixture_for_scene as _run_vlm_fixture_for_scene
                except Exception as e:
                    logger.error("vlm_fixture stage import failed: %s", str(e), extra={"stage": "vlm_fixture"})
                    raise
                for scene in host_scenes:
                    scene_path = os.path.join(scenes_root, scene)
                    try:
                        _run_vlm_fixture_for_scene(
                            scene_dir=scene_path,
                            out_dir_name=str(getattr(args, "vlm_fixture_out_dir_name", "vlm_eval")),
                            device="cpu",
                            model_id=str(getattr(args, "vlm_fixture_model_id", "Qwen/Qwen2.5-VL-7B-Instruct")),
                            prompt_text=fixture_prompt,
                            src_subdir=str(getattr(args, "vlm_fixture_src_subdir", "masked_image")),
                            dst_subdir=str(getattr(args, "vlm_fixture_dest_subdir", "masked_image_nofix")),
                            max_images_per_object=int(getattr(args, "vlm_fixture_max_images", 0)),
                        )
                    except Exception as e:
                        logger.warning("vlm_fixture cpu scene error: %s err=%s", scene_path, str(e), extra={"stage": "vlm_fixture", "scene": scene})
        except Exception as e:
            logger.error("vlm_fixture stage failed: %s", str(e), extra={"stage": "vlm_fixture"})

    # Extract CA1M filter attributes into per-object files
    if "ca1m_attrs" in stages:
        try:
            logger.info("CA1M Attrs Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                        args.extract_to or args.base_dir, args.host_index, args.total_hosts)
            try:
                from stage_ca1m_attrs import run_ca1m_attrs_for_scenes_sharded as _run_ca1m_attrs
            except Exception as e:
                logger.error("ca1m_attrs import failed: %s", str(e), extra={"stage": "ca1m_attrs"})
                raise
            scenes_root = args.extract_to or args.base_dir
            ok = _run_ca1m_attrs(
                scenes_root,
                int(args.host_index) if args.host_index is not None else 0,
                int(args.total_hosts) if args.total_hosts is not None else 1,
            )
            if not ok:
                logger.warning("ca1m_attrs stage finished with no successful scenes")
            else:
                logger.info("ca1m_attrs stage completed successfully")
        except Exception as e:
            logger.error("ca1m_attrs stage failed: %s", str(e), extra={"stage": "ca1m_attrs"})

    if "mask_vis" in stages:
        try:
            logger.info("MaskVis Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                        args.extract_to or args.base_dir, args.host_index, args.total_hosts)
            try:
                from stage_mask_vis import run_mask_vis_for_scenes_sharded as _run_mask_vis
            except Exception as e:
                logger.error("mask_vis import failed: %s", str(e), extra={"stage": "mask_vis"})
                raise
            scenes_root = args.extract_to or args.base_dir
            ok = _run_mask_vis(
                scenes_root,
                int(args.host_index) if args.host_index is not None else 0,
                int(args.total_hosts) if args.total_hosts is not None else 1,
                out_dir_name=str(getattr(args, "mask_vis_out", "masked_image")),
                sources=None,
                alpha=0.5,
            )
            if not ok:
                logger.warning("mask_vis stage finished with no successful scenes")
            else:
                logger.info("mask_vis stage completed successfully")
        except Exception as e:
            logger.error("mask_vis stage failed: %s", str(e), extra={"stage": "mask_vis"})

    # GetView 过滤阶段（在 VLM 前执行的边缘/覆盖率/连通性过滤）
    if "get_view" in stages:
        try:
            logger.info("GetView Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                        getattr(args, "gv_scenes_dir", None) or args.extract_to or args.base_dir,
                        args.host_index, args.total_hosts)

            scenes_root = getattr(args, "gv_scenes_dir", None) or args.extract_to or args.base_dir

            try:
                all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                all_scenes.sort()
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                else:
                    host_scenes = all_scenes
                logger.info("GetView host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))
            except Exception as e:
                logger.error("list scenes failed: %s", str(e), extra={"stage": "get_view"})
                host_scenes = []

            try:
                from stage_get_view import run_get_view_for_scene as _run_get_view_for_scene
            except Exception as e:
                logger.error("get_view import failed: %s", str(e), extra={"stage": "get_view"})
                raise

            # CPU 即可
            for scene in host_scenes:
                scene_path = os.path.join(scenes_root, scene)
                try:
                    _run_get_view_for_scene(
                        scene_dir=scene_path,
                        mask_source=str(getattr(args, "gv_mask_source", "sam_mask_sam2")),
                        min_coverage=float(getattr(args, "gv_min_coverage", 4.0)),
                        max_coverage=float(getattr(args, "gv_max_coverage", 70.0)),
                        max_edge_pixels=int(getattr(args, "gv_max_edge_pixels", 20)),
                        single_component_only=bool(getattr(args, "gv_single_component_only", True)),
                        max_images_after=int(getattr(args, "gv_max_images_after", 10)),
                        rebuild_masked=bool(getattr(args, "gv_rebuild_masked", False)),
                    )
                except Exception as e:
                    logger.warning("get_view scene failed: %s error=%s", scene_path, str(e), extra={"stage": "get_view", "scene": scene})
        except Exception as e:
            logger.error("get_view stage failed: %s", str(e), extra={"stage": "get_view"})

    if "reconviagen" in stages:
        try:
            print("=" * 80)
            print("ReconViaGen Stage STARTING")
            print("=" * 80)
            logger.info("ReconViaGen Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                        args.reconviagen_scenes_dir or args.extract_to or args.base_dir,
                        args.host_index, args.total_hosts)
            
            # 场景根目录
            scenes_root = args.reconviagen_scenes_dir or args.extract_to or args.base_dir
            print(f"[ReconViaGen] Scenes root: {scenes_root}")
            
            # 当前主机负责的场景
            try:
                all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                all_scenes.sort()
                print(f"[ReconViaGen] Found {len(all_scenes)} total scenes")
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                    print(f"[ReconViaGen] Host {args.host_index}/{args.total_hosts} processing {len(host_scenes)} scenes")
                else:
                    host_scenes = all_scenes
                    print(f"[ReconViaGen] Single host mode, processing all {len(host_scenes)} scenes")
                logger.info("ReconViaGen host shard scenes=%d (from total=%d)",
                           int(len(host_scenes)), int(len(all_scenes)))
                
                # 打印前几个场景名称
                if len(host_scenes) > 0:
                    print(f"[ReconViaGen] First few scenes: {host_scenes[:3]}")
            except Exception as e:
                print(f"[ReconViaGen ERROR] Failed to list scenes: {e}")
                logger.error("list scenes failed: %s", str(e), extra={"stage": "reconviagen"})
                host_scenes = []
            
            # GPU 列表
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_reconviagen = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_reconviagen = detect_gpus_safely()
            
            if len(gpus_for_reconviagen) > 0:
                chunks_for_reconviagen = split_chunks(host_scenes, len(gpus_for_reconviagen))
                print(f"[ReconViaGen] Using GPUs: {gpus_for_reconviagen}")
                print(f"[ReconViaGen] Spawning {len(gpus_for_reconviagen)} GPU workers")
                logger.info("ReconViaGen parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_reconviagen]))
                procs_reconviagen: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_reconviagen):
                    subset = chunks_for_reconviagen[i] if i < len(chunks_for_reconviagen) else []
                    print(f"[ReconViaGen] GPU {gpu_idx}: {len(subset)} scenes")
                    if len(subset) > 0:
                        print(f"[ReconViaGen] GPU {gpu_idx} scenes: {subset[:2]}...")
                    p = mp.Process(target=reconviagen_gpu_worker, args=(gpu_idx, subset, scenes_root, args))
                    p.start()
                    procs_reconviagen.append(p)
                print(f"[ReconViaGen] Waiting for {len(procs_reconviagen)} workers to complete...")
                for p in procs_reconviagen:
                    p.join()
                print("[ReconViaGen] All workers completed!")
                logger.info("ReconViaGen Stage completed across %d GPUs", int(len(gpus_for_reconviagen)))
            else:
                print("[ReconViaGen ERROR] No GPUs detected!")
                logger.warning("No GPUs detected for ReconViaGen; skipping (CPU mode not recommended)")
        except Exception as e:
            logger.error("reconviagen stage failed: %s", str(e), extra={"stage": "reconviagen"})

    # CA-1M-Filter 阶段

    # 对象列表
    # if args.obj_ids:
    #     obj_ids = [x.strip() for x in args.obj_ids.split(',') if x.strip()]
    # else:
    #     obj_ids = [d for d in os.listdir(args.base_dir) if os.path.isdir(os.path.join(args.base_dir, d))]
    #     obj_ids.sort()
    # logger.info("total objects=%d base_dir=%s", int(len(obj_ids)), args.base_dir)

    # # GPU 列表
    # if args.gpus is not None and len(str(args.gpus).strip()) > 0:
    #     gpus = [int(x) for x in str(args.gpus).split(',') if x.strip()]
    # else:
    #     gpus = detect_gpus_safely()

    # num_workers = max(1, len(gpus))
    # chunks = split_chunks(obj_ids, num_workers)
    # logger.info("workers=%d gpus=%s", int(num_workers), ",".join([str(x) for x in gpus]) if len(gpus) else "CPU")

    # procs: List[mp.Process] = []
    # if num_workers == 1:
    #     gpu_idx = gpus[0] if len(gpus) > 0 else None
    #     worker(gpu_idx, chunks[0] if len(chunks) > 0 else [], args)
    #     return

    # for i in range(num_workers):
    #     gpu_idx = gpus[i] if i < len(gpus) else None
    #     ch = chunks[i] if i < len(chunks) else []
    #     p = mp.Process(target=worker, args=(gpu_idx, ch, args))
    #     p.start()
    #     procs.append(p)

    # for p in procs:
    #     p.join()


if __name__ == "__main__":
    main()
