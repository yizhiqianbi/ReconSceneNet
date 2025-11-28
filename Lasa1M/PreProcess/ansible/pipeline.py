"""
多 GPU 并行流水线：PCD -> PRIORS(mask) -> SAM 分割

按对象目录粒度并行：每块 GPU 运行一个子进程，串行处理分配到的对象列表。

依赖：
  - torch (用于检测 GPU 与 SAM 推理)
  - open3d, cv2, numpy

用法示例：
  python pipeline.py \
    --base_dir /root/autodl-tmp/hubin/ml-cubifyanything/data/organize_with_objid \
    --stages extract,pcd,priors,sam,center_crop_sr\
    --gpus 0,1 \
    --skip_existing
"""

from __future__ import annotations

import os
import sys
import argparse
import math
from typing import List, Optional
import multiprocessing as mp
import json

from pipeline_utils import get_logger
import subprocess
import warnings

TRELLIS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "TRELLIS"))
if TRELLIS_ROOT not in sys.path:
    sys.path.insert(0, TRELLIS_ROOT)


def _optional_str(value: object) -> Optional[str]:
    """
    Normalize optional string-like values coming from argparse.

    Treats None, empty strings, and literal 'none' (case-insensitive) as None.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text or text.lower() == "none":
        return None
    return text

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
    p.add_argument("--reconviagen_output_subdir", type=str, default="output_sr",
                   help="ReconViaGen: 输出子目录名")
    p.add_argument("--reconviagen_image_rel_path", type=str, default="masked_image/sam_mask_sam2",
                   help="ReconViaGen: 对象内用于读取图像的相对路径")
    p.add_argument("--reconviagen_obj_ids", type=str, default=None,
                   help="ReconViaGen: 仅处理这些对象ID（逗号分隔；可选）")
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
    p.add_argument("--reconviagen_filter_mode", type=str, default="none",
                   help="ReconViaGen: 过滤模式（none/strict_no_boundary）")
    p.add_argument("--reconviagen_filter_min_images", type=int, default=3,
                   help="ReconViaGen: 过滤后最少保留图片数量")
    p.add_argument("--reconviagen_filter_max_images", type=int, default=6,
                   help="ReconViaGen: 过滤后最多保留图片数量")
    p.add_argument("--reconviagen_filter_threshold", type=int, default=10,
                   help="ReconViaGen: 前景阈值（RGB 三通道和）")
    p.add_argument("--reconviagen_filter_sample_mode", type=str, default="uniform",
                   help="ReconViaGen: 采样模式（uniform/random/first/head）")
    p.add_argument("--reconviagen_filter_seed", type=int, default=None,
                   help="ReconViaGen: 随机采样时的种子（默认结合对象路径生成）")

    # Trellis 多视图 3D 阶段
    p.add_argument("--trellis_scenes_dir", type=str, default=None,
                   help="Trellis: 场景根目录（默认使用 --to_inpaint_out_root/train_scenes 或 --extract_to）")
    p.add_argument("--trellis_mask_rel_path", type=str, default="masked_image/sam_mask_sam2",
                   help="Trellis: 对象目录内用于读取图像的相对路径")
    p.add_argument("--trellis_output_subdir", type=str, default="output_trellis",
                   help="Trellis: 输出子目录名")
    p.add_argument("--trellis_min_images", type=int, default=3,
                   help="Trellis: 参与生成的最少视图数量")
    p.add_argument("--trellis_max_images", type=int, default=6,
                   help="Trellis: 参与生成的最多视图数量")
    p.add_argument("--trellis_alpha_threshold", type=int, default=8,
                   help="Trellis: 前景 alpha 判定阈值")
    p.add_argument("--trellis_edge_margin", type=int, default=1,
                   help="Trellis: 与边界的安全间隔（像素）")
    p.add_argument("--trellis_max_boundary_pixels", type=int, default=0,
                   help="Trellis: 允许的最大边界前景像素数")
    p.add_argument("--trellis_skip_existing", action="store_true",
                   help="Trellis: 跳过已有输出的对象")
    p.add_argument("--trellis_seed", type=int, default=0,
                   help="Trellis: 基础随机种子")
    p.add_argument("--trellis_seed_by_object", action="store_true", default=True,
                   help="Trellis: 是否按对象哈希修正随机种子（默认开启）")
    p.add_argument("--trellis_disable_seed_by_object", action="store_false", dest="trellis_seed_by_object",
                   help="Trellis: 禁用按对象哈希修正随机种子")
    p.add_argument("--trellis_ss_guidance_strength", type=float, default=7.5,
                   help="Trellis: Sparse Structure CFG 强度")
    p.add_argument("--trellis_ss_sampling_steps", type=int, default=12,
                   help="Trellis: Sparse Structure 采样步数")
    p.add_argument("--trellis_slat_guidance_strength", type=float, default=3.0,
                   help="Trellis: SLAT CFG 强度")
    p.add_argument("--trellis_slat_sampling_steps", type=int, default=12,
                   help="Trellis: SLAT 采样步数")
    p.add_argument("--trellis_multiimage_algo", type=str, default="stochastic",
                   help="Trellis: 多图合成算法（stochastic/multidiffusion）")
    p.add_argument("--trellis_mesh_simplify", type=float, default=0.95,
                   help="Trellis: GLB 网格简化比率")
    p.add_argument("--trellis_texture_size", type=int, default=1024,
                   help="Trellis: 纹理贴图分辨率")
    p.add_argument("--trellis_video_frames", type=int, default=120,
                   help="Trellis: 渲染视频帧数")
    p.add_argument("--trellis_video_fps", type=int, default=15,
                   help="Trellis: 渲染视频帧率")
    p.add_argument("--trellis_device", type=str, default="cuda",
                   help="Trellis: 推理设备 cuda/cpu")
    p.add_argument("--trellis_model_id", type=str, default="microsoft/TRELLIS-image-large",
                   help="Trellis: 模型标识或本地路径")
    p.add_argument("--trellis_obj_ids", type=str, default=None,
                   help="Trellis: 仅处理这些对象ID（逗号分隔，可选）")
    p.add_argument("--trellis_max_objects", type=int, default=0,
                   help="Trellis: 每个 worker 最多处理的对象数（0 表示不限）")
    p.add_argument("--trellis_gpus", type=str, default=None,
                   help="Trellis: 使用的 GPU 列表（逗号分隔，优先于 --gpus）")

    # Trellis 单图 Doubao 阶段
    p.add_argument("--trellis_doubao_base_dir", type=str,
                   default="/root/csz/public-data/CA-1M/by_obj_id/extract_complete_results",
                   help="TrellisDoubao: 根目录（scene_id/obj_id 结构，包含 result_01.png）")
    p.add_argument("--trellis_doubao_output_subdir", type=str, default="output_trellis_imgen",
                   help="TrellisDoubao: 输出子目录名")
    p.add_argument("--trellis_doubao_base_seed", type=int, default=1,
                   help="TrellisDoubao: 基础随机种子（按任务偏移）")
    p.add_argument("--trellis_doubao_skip_existing", action="store_true", default=True,
                   help="TrellisDoubao: 跳过已存在 GLB/PLY 的对象")
    p.add_argument("--trellis_doubao_process_existing", action="store_false", dest="trellis_doubao_skip_existing",
                   help="TrellisDoubao: 强制重新处理已有输出")
    p.add_argument("--trellis_doubao_max_tasks", type=int, default=None,
                   help="TrellisDoubao: 限制处理任务数量（调试用）")
    p.add_argument("--trellis_doubao_mesh_simplify", type=float, default=0.95,
                   help="TrellisDoubao: GLB 网格简化比率")
    p.add_argument("--trellis_doubao_texture_size", type=int, default=1024,
                   help="TrellisDoubao: 纹理贴图分辨率")
    p.add_argument("--trellis_doubao_model_id", type=str, default="microsoft/TRELLIS-image-large",
                   help="TrellisDoubao: 模型标识或本地路径")
    p.add_argument("--trellis_doubao_device", type=str, default="cuda",
                   help="TrellisDoubao: 推理设备 cuda/cpu")
    p.add_argument("--trellis_doubao_gpus", type=str, default=None,
                   help="TrellisDoubao: 使用的 GPU 列表（逗号分隔，留空表示使用全部可见 GPU）")

    # To-Inpaint 准备阶段（分类 + 拷贝）
    p.add_argument("--to_inpaint_scenes_dir", type=str, default=None,
                   help="ToInpaint: 场景根目录（默认使用 --extract_to 或 --base_dir）")
    p.add_argument("--to_inpaint_out_root", type=str, default=os.path.expanduser("~/public-data/CA-1M/to_inpaint"),
                   help="ToInpaint: 输出根目录（保留 train_scenes/<scene>/<obj> 结构）")
    p.add_argument("--to_inpaint_mask_source", type=str, default="sam_mask_sam2",
                   help="ToInpaint: 遮罩来源子目录名（位于 masked_image 下）")
    p.add_argument("--to_inpaint_edge_threshold", type=int, default=1,
                   help="ToInpaint: 贴边前景像素阈值（>= 判定为超出边界型）")
    p.add_argument("--to_inpaint_occl_ratio_thr", type=float, default=0.65,
                   help="ToInpaint: bbox 填充率阈值（<= 判定为遮挡型）")
    p.add_argument("--to_inpaint_copy_raw", action="store_true",
                   help="ToInpaint: 是否同时拷贝 raw_jpg 中对应原图")
    p.add_argument("--to_inpaint_copy_all", action="store_true",
                   help="ToInpaint: 是否为 VLM 判别拷贝所有图（推荐开启）")
    p.add_argument("--to_inpaint_vlm_enable", action="store_true",
                   help="ToInpaint: 通过 VLM 对 raw+masked 进行判别")
    p.add_argument("--to_inpaint_vlm_model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct",
                   help="ToInpaint: VLM 模型 ID")
    p.add_argument("--to_inpaint_vlm_device", type=str, default="cuda",
                   help="ToInpaint: VLM 推理设备")
    p.add_argument("--to_inpaint_vlm_prompt_file", type=str, default=None,
                   help="ToInpaint: VLM 自定义提示词文件（可选）")

    # Grounded-SAM 遮挡掩码阶段
    p.add_argument("--inpaint_groundsam_to_inpaint_root", type=str, default=None,
                   help="Grounded-SAM: stage_to_inpaint 输出根目录（包含 index/ 与 train_scenes/）")
    p.add_argument("--inpaint_groundsam_output_subdir", type=str, default="occlusion_mask/grounded_sam2_union",
                   help="Grounded-SAM: 输出相对子目录（位于对象目录下）")
    p.add_argument("--inpaint_groundsam_mask_source", type=str, default="sam_mask_sam2",
                   help="Grounded-SAM: 输入遮罩来源子目录（位于 masked_image 下）")
    p.add_argument("--inpaint_groundsam_box_threshold", type=float, default=0.30,
                   help="Grounded-SAM: GroundingDINO 框阈值")
    p.add_argument("--inpaint_groundsam_text_threshold", type=float, default=0.25,
                   help="Grounded-SAM: GroundingDINO 文本阈值")
    p.add_argument("--inpaint_groundsam_device", type=str, default="cuda",
                   help="Grounded-SAM: 推理设备（cuda/cpu）")
    p.add_argument("--inpaint_groundsam_overwrite", action="store_true",
                   help="Grounded-SAM: 覆盖已有掩码")
    p.add_argument("--inpaint_groundsam_visualize", action="store_true",
                   help="Grounded-SAM: 生成可视化叠加图（耗时）")
    p.add_argument("--inpaint_groundsam_max_items", type=int, default=None,
                   help="Grounded-SAM: 每个场景最多处理的视图数量")
    p.add_argument("--inpaint_groundsam_only_needs", action="store_true",
                   help="Grounded-SAM: 仅处理 needs_completion=true 的条目")
    p.add_argument("--inpaint_groundsam_only_occlusion", action="store_true",
                   help="Grounded-SAM: 仅处理 type=occlusion 的条目")
    p.add_argument("--inpaint_groundsam_skip_empty_prompts", action="store_true",
                   help="Grounded-SAM: 跳过无有效提示词的条目")
    p.add_argument("--inpaint_groundsam_dry_run", action="store_true",
                   help="Grounded-SAM: 仅打印计划，不实际调用模型")
    p.add_argument("--inpaint_groundsam_source_scenes_root", type=str, default=None,
                   help="Grounded-SAM: 原始 scene 根目录（用于补全缺失 raw_jpg）")
    p.add_argument("--inpaint_groundsam_grounded_root", type=str, default=None,
                   help="Grounded-SAM: Grounded-SAM-2 仓库路径（默认 /root/csz/code/Grounded-SAM-2）")
    p.add_argument("--inpaint_groundsam_sam2_config", type=str, default=None,
                   help="Grounded-SAM: SAM2 配置文件")
    p.add_argument("--inpaint_groundsam_sam2_checkpoint", type=str, default=None,
                   help="Grounded-SAM: SAM2 权重路径")
    p.add_argument("--inpaint_groundsam_grounding_config", type=str, default=None,
                   help="Grounded-SAM: GroundingDINO 配置文件")
    p.add_argument("--inpaint_groundsam_grounding_checkpoint", type=str, default=None,
                   help="Grounded-SAM: GroundingDINO 权重路径")
    p.add_argument("--inpaint_groundsam_max_scenes", type=int, default=None,
                   help="Grounded-SAM: 最多处理的场景数量（调试用）")

    # Center-crop + Real-ESRGAN stage
    p.add_argument("--center_crop_sr_scenes_dir", type=str, default=None,
                   help="CenterCrop+SR: 场景根目录（默认使用 --extract_to 或 --base_dir）")
    p.add_argument("--center_crop_sr_mask_source", type=str, default="sam_mask_sam2",
                   help="CenterCrop+SR: masked_image 下的来源子目录名")
    p.add_argument("--center_crop_sr_resolution", type=int, default=0,
                   help="CenterAlign+SR: 当前实现不裁剪不缩放，仅平移居中（该参数忽略）")
    p.add_argument("--center_crop_sr_overwrite", action="store_true",
                   help="CenterCrop+SR: 覆盖已有输出")
    p.add_argument("--center_crop_sr_model_name", type=str, default="RealESRGAN_x4plus",
                   help="CenterCrop+SR: Real-ESRGAN 模型名")
    p.add_argument("--center_crop_sr_outscale", type=int, default=4,
                   help="CenterCrop+SR: 放大倍数 (2/4)")
    p.add_argument("--center_crop_sr_tile", type=int, default=0,
                   help="CenterCrop+SR: tile 大小 (0 代表不分块)")
    p.add_argument("--center_crop_sr_tile_pad", type=int, default=10,
                   help="CenterCrop+SR: tile padding")
    p.add_argument("--center_crop_sr_scene_ids", type=str, default=None,
                   help="CenterCrop+SR: 仅处理这些 scene（逗号分隔；可选）")
    p.add_argument("--center_crop_sr_obj_ids", type=str, default=None,
                   help="CenterCrop+SR: 仅处理这些 obj（逗号分隔；暂未使用，预留）")

    # Align Scene 阶段参数（对象mesh与点云配准，基于 VGGT + MASt3R）
    p.add_argument("--align_scene_scenes_dir", type=str, default="/root/csz/public-data/CA-1M/by_obj_id/train_scenes",
                   help="AlignScene: 场景根目录（输入）")
    p.add_argument("--align_scene_output_root", type=str, default="/root/csz/public-data/CA-1M/by_obj_id/aligned_scenes",
                   help="AlignScene: 输出根目录（独立于输入目录）")
    p.add_argument("--align_scene_gpus", type=str, default=None,
                   help="AlignScene: 使用的GPU列表（逗号分隔，优先于 --gpus）")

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
    filter_mode = str(getattr(args, "reconviagen_filter_mode", "none") or "none").lower()
    try:
        import stage_reconviagen_filter6 as recon_stage  # type: ignore
        # if filter_mode != "none":
        #     import stage_reconviagen_filter6 as recon_stage  # type: ignore
        # else:
        #     import stage_reconviagen as recon_stage  # type: ignore
        _run_reconviagen_for_scene = recon_stage.run_reconviagen_for_scene
        init_reconviagen_models_once = recon_stage.init_reconviagen_models_once
    except Exception as e:
        logger.error("failed to import reconviagen stage module: %s", str(e), extra=extra)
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
        "refine": str(getattr(args, "reconviagen_refine", "No")),
        "registration_num_frames": int(getattr(args, "reconviagen_registration_num_frames", 30)),
        "trellis_stage1_lr": float(getattr(args, "reconviagen_trellis_stage1_lr", 1e-1)),
        "trellis_stage1_start_t": float(getattr(args, "reconviagen_trellis_stage1_start_t", 0.6)),
        "trellis_stage2_lr": float(getattr(args, "reconviagen_trellis_stage2_lr", 1e-1)),
        "trellis_stage2_start_t": float(getattr(args, "reconviagen_trellis_stage2_start_t", 0.6)),
        "mesh_simplify": float(getattr(args, "reconviagen_mesh_simplify", 0.8)),
        "texture_size": int(getattr(args, "reconviagen_texture_size", 1024)),
        "save_gaussian": bool(getattr(args, "reconviagen_save_gaussian", True)),
        "image_rel_path": str(getattr(args, "reconviagen_image_rel_path", "masked_image/sam_mask_sam2")),
        "output_subdir": str(getattr(args, "reconviagen_output_subdir", "output2")),
    }

    if filter_mode != "none":
        reconviagen_kwargs.update({
            "filter_min_images": int(getattr(args, "reconviagen_filter_min_images", 3)),
            "filter_max_images": int(getattr(args, "reconviagen_filter_max_images", 6)),
            "filter_threshold": int(getattr(args, "reconviagen_filter_threshold", 10)),
            "filter_sample_mode": str(getattr(args, "reconviagen_filter_sample_mode", "uniform")),
            "filter_strict_no_boundary": filter_mode in {"strict_no_boundary", "boundary_free", "no_boundary"},
        })
        filter_seed = getattr(args, "reconviagen_filter_seed", None)
        if filter_seed is not None:
            reconviagen_kwargs["filter_random_seed"] = int(filter_seed)

    # 可选：限制只处理部分对象ID
    only_obj_ids_arg = getattr(args, "reconviagen_obj_ids", None)
    if only_obj_ids_arg:
        try:
            only_set = {s.strip() for s in str(only_obj_ids_arg).split(',') if s.strip()}
        except Exception:
            only_set = set()
        if len(only_set) > 0:
            reconviagen_kwargs["only_obj_ids"] = only_set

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


def trellis_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    logger = get_logger("trellis_worker")
    extra = {"gpu": str(gpu_idx), "stage": "trellis"}
    if gpu_idx >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_trellis import run_trellis_for_scene as _run_trellis_for_scene
        from stage_trellis import init_trellis_pipeline_once
    except Exception as e:
        logger.error("failed to import stage_trellis: %s", str(e), extra=extra)
        return

    stage_args = argparse.Namespace(
        mask_rel_path=str(getattr(args, "trellis_mask_rel_path", "masked_image/sam_mask_sam2")),
        output_subdir=str(getattr(args, "trellis_output_subdir", "output_trellis")),
        min_images=int(getattr(args, "trellis_min_images", 3)),
        max_images=int(getattr(args, "trellis_max_images", 6)),
        alpha_threshold=int(getattr(args, "trellis_alpha_threshold", 8)),
        edge_margin=int(getattr(args, "trellis_edge_margin", 1)),
        max_boundary_pixels=int(getattr(args, "trellis_max_boundary_pixels", 0)),
        skip_existing=bool(getattr(args, "trellis_skip_existing", False)),
        seed=int(getattr(args, "trellis_seed", 0)),
        seed_by_object=bool(getattr(args, "trellis_seed_by_object", True)),
        ss_guidance_strength=float(getattr(args, "trellis_ss_guidance_strength", 7.5)),
        ss_sampling_steps=int(getattr(args, "trellis_ss_sampling_steps", 12)),
        slat_guidance_strength=float(getattr(args, "trellis_slat_guidance_strength", 3.0)),
        slat_sampling_steps=int(getattr(args, "trellis_slat_sampling_steps", 12)),
        multiimage_algo=str(getattr(args, "trellis_multiimage_algo", "stochastic")),
        mesh_simplify=float(getattr(args, "trellis_mesh_simplify", 0.95)),
        texture_size=int(getattr(args, "trellis_texture_size", 1024)),
        video_frames=int(getattr(args, "trellis_video_frames", 120)),
        video_fps=int(getattr(args, "trellis_video_fps", 15)),
        device=str(getattr(args, "trellis_device", "cuda")),
        model_id=str(getattr(args, "trellis_model_id", "microsoft/TRELLIS-image-large")),
        max_objects=int(getattr(args, "trellis_max_objects", 0)),
    )

    try:
        init_trellis_pipeline_once(model_id=stage_args.model_id, device=stage_args.device)
    except Exception as e:
        logger.error("failed to initialize Trellis pipeline: %s", str(e), extra=extra)
        return

    obj_ids_arg = getattr(args, "trellis_obj_ids", None)
    if obj_ids_arg:
        try:
            only_obj_ids = {s.strip() for s in str(obj_ids_arg).split(",") if s.strip()}
        except Exception:
            only_obj_ids = None
    else:
        only_obj_ids = None

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("trellis scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_trellis_for_scene(scene_path, stage_args, only_obj_ids=only_obj_ids)
            logger.info("trellis scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("trellis scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def to_inpaint_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    logger = get_logger("to_inpaint_worker")
    # align with other workers; GPUs are just used for sharding here
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "to_inpaint"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from stage_to_inpaint import run_to_inpaint_for_scene as _run_to_inpaint_for_scene
    except Exception as e:
        logger.error("failed to import run_to_inpaint_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("to_inpaint scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_to_inpaint_for_scene(
                
                scene_dir=scene_path,
                out_root=str(getattr(args, "to_inpaint_out_root", os.path.expanduser("~/public-data/CA-1M/to_inpaint"))),
                mask_source=str(getattr(args, "to_inpaint_mask_source", "sam_mask_sam2")),
                edge_threshold=int(getattr(args, "to_inpaint_edge_threshold", 1)),
                occl_fill_ratio_thr=float(getattr(args, "to_inpaint_occl_ratio_thr", 0.65)),
                copy_raw=bool(getattr(args, "to_inpaint_copy_raw", True)),
                copy_all_for_vlm=bool(getattr(args, "to_inpaint_copy_all", True)),
                vlm_enable=bool(getattr(args, "to_inpaint_vlm_enable", True)),
                vlm_model_id=str(getattr(args, "to_inpaint_vlm_model_id", "Qwen/Qwen2.5-VL-7B-Instruct")),
                vlm_device=str(getattr(args, "to_inpaint_vlm_device", "cuda")),
                vlm_prompt_file=_optional_str(getattr(args, "to_inpaint_vlm_prompt_file", None)),
            )
            logger.info("to_inpaint scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("to_inpaint scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def inpaint_groundsam_worker(gpu_idx: int, scene_ids: List[str], args: argparse.Namespace) -> None:
    logger = get_logger("inpaint_groundsam_worker")
    extra = {"gpu": str(gpu_idx), "stage": "inpaint_groundsam"}
    if gpu_idx >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    primary_to_root = _optional_str(getattr(args, "inpaint_groundsam_to_inpaint_root", None))
    if primary_to_root:
        to_root = primary_to_root
    else:
        to_root = str(getattr(args, "to_inpaint_out_root", os.path.expanduser("~/public-data/CA-1M/to_inpaint")))
    to_root = os.path.expanduser(to_root)
    max_items_arg = getattr(args, "inpaint_groundsam_max_items", None)
    if max_items_arg in (None, "", 0):
        max_items = None
    else:
        try:
            max_items = int(max_items_arg)
        except Exception:
            max_items = None

    try:
        from stage_inpaint_mask_by_groundsam import run_groundsam_for_scene as _run_groundsam_for_scene
    except Exception as exc:
        logger.error("failed to import run_groundsam_for_scene: %s", str(exc), extra=extra)
        return

    for scene_id in scene_ids:
        try:
            logger.info("groundsam scene start: %s", scene_id, extra={**extra, "scene": scene_id})
            stats = _run_groundsam_for_scene(
                scene=scene_id,
                to_inpaint_root=to_root,
                output_subdir=str(getattr(args, "inpaint_groundsam_output_subdir", "occlusion_mask/grounded_sam2_union")),
                mask_source=str(getattr(args, "inpaint_groundsam_mask_source", "sam_mask_sam2")),
                grounded_sam_root=_optional_str(getattr(args, "inpaint_groundsam_grounded_root", None)),
                sam2_config=_optional_str(getattr(args, "inpaint_groundsam_sam2_config", None)),
                sam2_checkpoint=_optional_str(getattr(args, "inpaint_groundsam_sam2_checkpoint", None)),
                grounding_config=_optional_str(getattr(args, "inpaint_groundsam_grounding_config", None)),
                grounding_checkpoint=_optional_str(getattr(args, "inpaint_groundsam_grounding_checkpoint", None)),
                device=str(getattr(args, "inpaint_groundsam_device", "cuda")),
                box_threshold=float(getattr(args, "inpaint_groundsam_box_threshold", 0.30)),
                text_threshold=float(getattr(args, "inpaint_groundsam_text_threshold", 0.25)),
                overwrite=bool(getattr(args, "inpaint_groundsam_overwrite", False)),
                visualize=bool(getattr(args, "inpaint_groundsam_visualize", False)),
                max_items=max_items,
                only_needs_completion=bool(getattr(args, "inpaint_groundsam_only_needs", False)),
                only_occlusion=bool(getattr(args, "inpaint_groundsam_only_occlusion", False)),
                skip_empty_prompts=bool(getattr(args, "inpaint_groundsam_skip_empty_prompts", False)),
                dry_run=bool(getattr(args, "inpaint_groundsam_dry_run", False)),
                source_scenes_root=_optional_str(getattr(args, "inpaint_groundsam_source_scenes_root", None)),
                log_level=str(getattr(args, "log_level", "INFO")),
            )
            logger.info(
                "groundsam scene done: %s items=%s generated=%s non_empty=%s",
                scene_id,
                stats.get("items_processed"),
                stats.get("items_generated"),
                stats.get("masks_non_empty"),
                extra={**extra, "scene": scene_id},
            )
        except Exception as exc:
            logger.warning("groundsam scene failed: %s error=%s", scene_id, str(exc), extra={**extra, "scene": scene_id})


def center_crop_sr_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    logger = get_logger("center_crop_sr_worker")
    if gpu_idx >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "center_crop_sr"}
    try:
        from stage_center_crop_sr import run_center_crop_sr_for_scene as _run_center_crop_sr_for_scene
    except Exception as e:
        logger.error("failed to import run_center_crop_sr_for_scene: %s", str(e), extra=extra)
        return

    for name in scene_names:
        scene_dir = os.path.join(scenes_root, name)
        try:
            logger.info("center_crop_sr scene start: %s", scene_dir, extra={**extra, "scene": name})
            only_objs = None
            if getattr(args, "center_crop_sr_obj_ids", None):
                try:
                    only_objs = {s.strip() for s in str(args.center_crop_sr_obj_ids).split(',') if s.strip()}
                except Exception:
                    only_objs = None
            cropped, srd = _run_center_crop_sr_for_scene(
                scene_dir=scene_dir,
                masked_rel_path=os.path.join("masked_image", str(getattr(args, "center_crop_sr_mask_source", "sam_mask_sam2"))),
                raw_subdir="raw_jpg",
                resolution=int(getattr(args, "center_crop_sr_resolution", 518)),
                overwrite=bool(getattr(args, "center_crop_sr_overwrite", True)),
                realesrgan_model_name=str(getattr(args, "center_crop_sr_model_name", "RealESRGAN_x4plus")),
                realesrgan_outscale=int(getattr(args, "center_crop_sr_outscale", 4)),
                realesrgan_tile=int(getattr(args, "center_crop_sr_tile", 0)),
                realesrgan_tile_pad=int(getattr(args, "center_crop_sr_tile_pad", 10)),
                gpu_local_id=0,
                only_obj_ids=only_objs,
            )
            logger.info("center_crop_sr scene done: %s cropped=%s sr_inputs=%s", scene_dir, str(cropped), str(srd), extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("center_crop_sr scene failed: %s error=%s", scene_dir, str(e), extra={**extra, "scene": name})


def align_scene_gpu_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    """Align scene worker: 对每个场景的对象mesh进行配准"""
    logger = get_logger("align_scene_worker")
    if gpu_idx >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx), "stage": "align_scene"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    
    try:
        from stage_align_scene_jinjian import run_align_scene_for_scene as _run_align_scene_for_scene
        from stage_align_scene_jinjian import init_align_models_once
    except Exception as e:
        logger.error("failed to import align_scene module: %s", str(e), extra=extra)
        return
    
    # 在 worker 启动时初始化模型一次
    logger.info("Initializing alignment models for GPU worker %s", str(gpu_idx), extra=extra)
    try:
        init_align_models_once(device="cuda")
        logger.info("Alignment models loaded successfully on GPU %s", str(gpu_idx), extra=extra)
    except Exception as e:
        logger.error("Failed to initialize alignment models: %s", str(e), extra=extra)
        return
    
    for name in scene_names:
        scene_path = os.path.join(scenes_root, name)
        try:
            logger.info("align_scene scene start: %s", scene_path, extra={**extra, "scene": name})
            _run_align_scene_for_scene(
                scene_dir=scene_path,
                output_root=str(getattr(args, "align_scene_output_root", "/root/csz/public-data/CA-1M/by_obj_id/aligned_scenes")),
                scene_id=name,
                skip_existing=bool(getattr(args, "skip_existing", True)),
            )
            logger.info("align_scene scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("align_scene scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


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

    # Center-crop + SR stage
    if "center_crop_sr" in stages:
        try:
            scenes_root = (
                getattr(args, "center_crop_sr_scenes_dir", None)
                or getattr(args, "extract_to", None)
                or args.base_dir
            )
            scenes_root = str(scenes_root)
            all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
            all_scenes.sort()

            # optional scene-id filter
            if getattr(args, "center_crop_sr_scene_ids", None):
                allow = {s.strip() for s in str(args.center_crop_sr_scene_ids).split(',') if s.strip()}
                all_scenes = [s for s in all_scenes if s in allow]

            if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
            else:
                host_scenes = all_scenes

            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_ccsr = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_ccsr = detect_gpus_safely()

            if len(gpus_for_ccsr) > 0:
                chunks = split_chunks(host_scenes, len(gpus_for_ccsr))
                logger.info("CenterCrop+SR parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_ccsr]))
                procs_ccsr: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_ccsr):
                    subset = chunks[i] if i < len(chunks) else []
                    if not subset:
                        continue
                    p = mp.Process(target=center_crop_sr_worker, args=(gpu_idx, subset, scenes_root, args))
                    p.start()
                    procs_ccsr.append(p)
                for p in procs_ccsr:
                    p.join()
                logger.info("CenterCrop+SR Stage completed across %d GPUs", int(len(gpus_for_ccsr)))
            else:
                logger.warning("No GPUs detected; running CenterCrop+SR in CPU mode")
                center_crop_sr_worker(-1, host_scenes, scenes_root, args)
        except Exception as e:
            logger.error("center_crop_sr stage failed: %s", str(e), extra={"stage": "center_crop_sr"})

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
                only_arg = getattr(args, "reconviagen_obj_ids", None)
                if only_arg:
                    # 明确将 scenes_root 视为一个 scene 目录，由 stage 内按 only_obj_ids 过滤对象
                    all_scenes = ["."]
                else:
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

    if "trellis" in stages:
        try:
            primary_root = getattr(args, "trellis_scenes_dir", None)
            if primary_root:
                scenes_root = primary_root
            else:
                to_inpaint_root = getattr(args, "to_inpaint_out_root", None)
                if to_inpaint_root:
                    scenes_root = os.path.join(os.path.expanduser(str(to_inpaint_root)), "train_scenes")
                else:
                    scenes_root = args.extract_to or args.base_dir
            scenes_root = os.path.expanduser(str(scenes_root))
            logger.info("Trellis Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                        scenes_root, args.host_index, args.total_hosts)

            all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
            all_scenes.sort()
            if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
            else:
                host_scenes = all_scenes
            logger.info("Trellis host shard scenes=%d (from total=%d)",
                        int(len(host_scenes)), int(len(all_scenes)))

            trellis_gpu_spec = getattr(args, "trellis_gpus", None)
            if trellis_gpu_spec is not None and len(str(trellis_gpu_spec).strip()) > 0:
                gpus_for_trellis = [int(x) for x in str(trellis_gpu_spec).split(',') if x.strip()]
            elif args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_trellis = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_trellis = detect_gpus_safely()

            if len(gpus_for_trellis) > 0:
                chunks_for_trellis = split_chunks(host_scenes, len(gpus_for_trellis))
                logger.info("Trellis parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_trellis]))
                procs_trellis: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_trellis):
                    subset = chunks_for_trellis[i] if i < len(chunks_for_trellis) else []
                    p = mp.Process(target=trellis_gpu_worker, args=(gpu_idx, subset, scenes_root, args))
                    p.start()
                    procs_trellis.append(p)
                for p in procs_trellis:
                    p.join()
                logger.info("Trellis Stage completed across %d GPUs", int(len(gpus_for_trellis)))
            else:
                logger.warning("No GPUs detected; running Trellis stage on CPU")
                trellis_gpu_worker(-1, host_scenes, scenes_root, args)
        except Exception as e:
            logger.error("trellis stage failed: %s", str(e), extra={"stage": "trellis"})

    if "trellis_doubao" in stages:
        try:
            base_dir = getattr(args, "trellis_doubao_base_dir", "/root/csz/public-data/CA-1M/by_obj_id/extract_complete_results")
            logger.info(
                "TrellisDoubao Stage starting: base_dir=%s host_index=%s total_hosts=%s",
                base_dir,
                args.host_index,
                args.total_hosts,
                extra={"stage": "trellis_doubao"},
            )
            try:
                from trellis_for_doubao import run_trellis_for_doubao as _run_trellis_for_doubao
            except Exception as imp_err:
                logger.error("trellis_doubao import failed: %s", str(imp_err), extra={"stage": "trellis_doubao"})
                raise

            gpu_spec = getattr(args, "trellis_doubao_gpus", None)
            if gpu_spec is not None and len(str(gpu_spec).strip()) > 0:
                try:
                    gpus_for_stage = [int(x) for x in str(gpu_spec).split(",") if x.strip()]
                    if len(gpus_for_stage) == 0:
                        gpus_for_stage = None
                except Exception:
                    gpus_for_stage = None
            else:
                gpus_for_stage = None

            max_tasks_raw = getattr(args, "trellis_doubao_max_tasks", None)
            if max_tasks_raw in (None, "", 0, "0"):
                max_tasks_val = None
            else:
                try:
                    max_tasks_val = int(max_tasks_raw)
                except Exception:
                    max_tasks_val = None

            skip_flag = getattr(args, "trellis_doubao_skip_existing", True)
            if isinstance(skip_flag, str):
                skip_existing = skip_flag.strip().lower() not in {"0", "false", "no"}
            else:
                skip_existing = bool(skip_flag)

            summary = _run_trellis_for_doubao(
                base_dir=base_dir,
                gpus=gpus_for_stage,
                base_seed=int(getattr(args, "trellis_doubao_base_seed", 1)),
                max_tasks=max_tasks_val,
                output_dir_name=str(getattr(args, "trellis_doubao_output_subdir", "output_trellis_imgen")),
                skip_existing=skip_existing,
                host_index=args.host_index,
                total_hosts=args.total_hosts,
                model_id=str(getattr(args, "trellis_doubao_model_id", "microsoft/TRELLIS-image-large")),
                device=str(getattr(args, "trellis_doubao_device", "cuda")),
                mesh_simplify=float(getattr(args, "trellis_doubao_mesh_simplify", 0.95)),
                texture_size=int(getattr(args, "trellis_doubao_texture_size", 1024)),
            )
            logger.info(
                "TrellisDoubao Stage completed: processed=%s skipped=%s failed=%s total=%s",
                summary.get("processed"),
                summary.get("skipped"),
                summary.get("failed"),
                summary.get("total"),
                extra={"stage": "trellis_doubao"},
            )
        except Exception as e:
            logger.error("trellis_doubao stage failed: %s", str(e), extra={"stage": "trellis_doubao"})

    # To-Inpaint prepare stage (classification + copy)
    if "to_inpaint" in stages:
        try:
            print("=" * 80)
            logger.info(
                "ToInpaint Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                args.to_inpaint_scenes_dir or args.extract_to or args.base_dir,
                args.host_index,
                args.total_hosts,
            )

            import os as _os
            scenes_root = args.to_inpaint_scenes_dir or args.extract_to or args.base_dir
            if scenes_root:
                scenes_root = _os.path.expanduser(str(scenes_root))
            print(f"[ToInpaint] Scenes root: {scenes_root}")

            try:
                all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                all_scenes.sort()
                print(f"[ToInpaint] Found {len(all_scenes)} total scenes")
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                    print(f"[ToInpaint] Host {args.host_index}/{args.total_hosts} processing {len(host_scenes)} scenes")
                else:
                    host_scenes = all_scenes
                    print(f"[ToInpaint] Single host mode, processing all {len(host_scenes)} scenes")
                logger.info("ToInpaint host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))
            except Exception as e:
                print(f"[ToInpaint ERROR] Failed to list scenes: {e}")
                logger.error("list scenes failed: %s", str(e), extra={"stage": "to_inpaint"})
                host_scenes = []

            # GPU sharding (just to parallelize)
            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_ti = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_ti = detect_gpus_safely()

            if len(gpus_for_ti) > 0:
                chunks_for_ti = split_chunks(host_scenes, len(gpus_for_ti))
                print(f"[ToInpaint] Using GPUs: {gpus_for_ti}")
                print(f"[ToInpaint] Spawning {len(gpus_for_ti)} workers")
                logger.info("ToInpaint parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_ti]))
                procs_ti: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_ti):
                    subset = chunks_for_ti[i] if i < len(chunks_for_ti) else []
                    p = mp.Process(target=to_inpaint_gpu_worker, args=(gpu_idx, subset, scenes_root, args))
                    p.start()
                    procs_ti.append(p)
                print(f"[ToInpaint] Waiting for {len(procs_ti)} workers to complete...")
                for p in procs_ti:
                    p.join()
                print("[ToInpaint] All workers completed!")
                logger.info("ToInpaint Stage completed across %d GPUs", int(len(gpus_for_ti)))
            else:
                print("[ToInpaint] No GPUs detected; running in single-process CPU mode")
                to_inpaint_gpu_worker(-1, host_scenes, scenes_root, args)
        except Exception as e:
            logger.error("to_inpaint stage failed: %s", str(e), extra={"stage": "to_inpaint"})

    # Grounded-SAM occlusion mask stage
    if "inpaint_groundsam" in stages:
        try:
            print("=" * 80)
            to_root = getattr(args, "inpaint_groundsam_to_inpaint_root", None)
            if not to_root:
                to_root = getattr(args, "to_inpaint_out_root", os.path.expanduser("~/public-data/CA-1M/to_inpaint"))
            to_root = os.path.expanduser(str(to_root))
            logger.info("GroundSAM Stage starting: to_root=%s", to_root)

            train_dir = os.path.join(to_root, "train_scenes")
            alt_dir = os.path.join(to_root, "scenes")
            if os.path.isdir(train_dir):
                candidate_dir = train_dir
            elif os.path.isdir(alt_dir):
                candidate_dir = alt_dir
            else:
                candidate_dir = to_root

            try:
                all_scenes = [d for d in os.listdir(candidate_dir) if os.path.isdir(os.path.join(candidate_dir, d))]
                all_scenes.sort()
                if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                    host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                    logger.info(
                        "GroundSAM host shard scenes=%d (from total=%d)",
                        int(len(host_scenes)),
                        int(len(all_scenes)),
                    )
                else:
                    host_scenes = all_scenes
            except Exception as exc:
                logger.error("GroundSAM list scenes failed: %s", str(exc), extra={"stage": "inpaint_groundsam"})
                host_scenes = []

            max_scenes_arg = getattr(args, "inpaint_groundsam_max_scenes", None)
            if max_scenes_arg not in (None, "", 0):
                try:
                    max_scenes = int(max_scenes_arg)
                    host_scenes = host_scenes[:max_scenes]
                except Exception:
                    pass

            if args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_stage = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_stage = detect_gpus_safely()

            if not host_scenes:
                logger.info("GroundSAM no scenes to process; skipping")
            elif len(gpus_for_stage) > 0:
                chunks = split_chunks(host_scenes, len(gpus_for_stage))
                logger.info("GroundSAM parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_stage]))
                procs_gs: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_stage):
                    subset = chunks[i] if i < len(chunks) else []
                    p = mp.Process(target=inpaint_groundsam_worker, args=(gpu_idx, subset, args))
                    p.start()
                    procs_gs.append(p)
                for p in procs_gs:
                    p.join()
                logger.info("GroundSAM Stage completed across %d GPUs", int(len(gpus_for_stage)))
            else:
                logger.info("GroundSAM running in single-process CPU mode")
                inpaint_groundsam_worker(-1, host_scenes, args)
        except Exception as exc:
            logger.error("inpaint_groundsam stage failed: %s", str(exc), extra={"stage": "inpaint_groundsam"})

    # Align Scene 阶段（对象mesh与点云配准）
    if "align_scene" in stages:
        try:
            print("=" * 80)
            print("AlignScene Stage STARTING")
            print("=" * 80)
            
            primary_root = getattr(args, "align_scene_scenes_dir", None)
            scenes_root = os.path.expanduser(str(primary_root)) if primary_root else (args.extract_to or args.base_dir)
            logger.info("Align Scene Stage starting: scenes_dir=%s host_index=%s total_hosts=%s",
                        scenes_root, args.host_index, args.total_hosts)
            print(f"[AlignScene] Scenes root: {scenes_root}")
            
            # 读取场景列表（可选：从 JSON 或目录读取）
            selected_scene_json_path = "/root/csz/public-data/CA-1M/by_obj_id/selected_scene_ids.json"
            try:
                if os.path.exists(selected_scene_json_path):
                    with open(selected_scene_json_path, "r") as f:
                        selected_all_scene_json = json.load(f)
                    all_scenes = selected_all_scene_json["scene_ids"]
                    print(f"[AlignScene] Loaded {len(all_scenes)} scenes from JSON")
                else:
                    all_scenes = [d for d in os.listdir(scenes_root) if os.path.isdir(os.path.join(scenes_root, d))]
                    print(f"[AlignScene] Found {len(all_scenes)} scenes from directory")
                all_scenes.sort()
            except Exception as e:
                logger.error("Failed to load scene list: %s", str(e), extra={"stage": "align_scene"})
                all_scenes = []
            
            # 主机分片
            if args.host_index is not None and args.total_hosts is not None and int(args.total_hosts) > 1:
                host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
                print(f"[AlignScene] Host {args.host_index}/{args.total_hosts} processing {len(host_scenes)} scenes")
            else:
                host_scenes = all_scenes
                print(f"[AlignScene] Single host mode, processing all {len(host_scenes)} scenes")
            logger.info("AlignScene host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))
            
            if len(host_scenes) > 0:
                print(f"[AlignScene] First few scenes: {host_scenes[:3]}")
            
            # GPU 列表
            align_scene_gpu_spec = getattr(args, "align_scene_gpus", None)
            if align_scene_gpu_spec is not None and len(str(align_scene_gpu_spec).strip()) > 0:
                gpus_for_align_scene = [int(x) for x in str(align_scene_gpu_spec).split(',') if x.strip()]
            elif args.gpus is not None and len(str(args.gpus).strip()) > 0:
                gpus_for_align_scene = [int(x) for x in str(args.gpus).split(',') if x.strip()]
            else:
                gpus_for_align_scene = detect_gpus_safely()
            
            if len(gpus_for_align_scene) > 0:
                chunks_for_align_scene = split_chunks(host_scenes, len(gpus_for_align_scene))
                print(f"[AlignScene] Using GPUs: {gpus_for_align_scene}")
                print(f"[AlignScene] Spawning {len(gpus_for_align_scene)} GPU workers")
                logger.info("Align Scene parallel on GPUs=%s", ",".join([str(x) for x in gpus_for_align_scene]))
                procs_align_scene: List[mp.Process] = []
                for i, gpu_idx in enumerate(gpus_for_align_scene):
                    subset = chunks_for_align_scene[i] if i < len(chunks_for_align_scene) else []
                    print(f"[AlignScene] GPU {gpu_idx}: {len(subset)} scenes")
                    if len(subset) > 0:
                        print(f"[AlignScene] GPU {gpu_idx} scenes: {subset[:2]}...")
                    p = mp.Process(target=align_scene_gpu_worker, args=(gpu_idx, subset, scenes_root, args))
                    p.start()
                    procs_align_scene.append(p)
                print(f"[AlignScene] Waiting for {len(procs_align_scene)} workers to complete...")
                for p in procs_align_scene:
                    p.join()
                print("[AlignScene] All workers completed!")
                logger.info("Align Scene Stage completed across %d GPUs", int(len(gpus_for_align_scene)))
            else:
                print("[AlignScene ERROR] No GPUs detected!")
                logger.warning("No GPUs detected for AlignScene; skipping")
        except Exception as e:
            logger.error("align_scene stage failed: %s", str(e), extra={"stage": "align_scene"})


    # if "align_scene_jinjian" in stages:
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
