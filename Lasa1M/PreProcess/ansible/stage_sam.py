# -*- coding: utf-8 -*-
"""
SAM2 视频分割模块

该模块使用 SAM2 (Segment Anything Model 2) 对视频序列进行目标分割。
主要功能包括：
1. 基于先验掩码或边界框选择目标对象
2. 使用 SAM2 进行视频序列分割
3. 应用 ROI 约束提高分割精度
4. 保存分割结果为掩码图像
"""
import os
import sys
import json
from typing import Dict, Any, List, Optional

import numpy as np
import cv2
import torch
import shutil

from pipeline_utils import ensure_dir
from pipeline_utils import get_logger

# 引入 SAM2 预测器
# REPO_ROOT = "/root/autodl-tmp/hubin/ml-cubifyanything"
# TOOLS_DIR = os.path.join(REPO_ROOT, "tools")
# if TOOLS_DIR not in sys.path:
#     sys.path.append(TOOLS_DIR)

from sam2.build_sam import build_sam2_video_predictor  # type: ignore


def _sorted_frames(video_dir: str):
    """
    获取视频目录中的图像帧文件列表，按文件名排序
    
    Args:
        video_dir (str): 视频帧目录路径
        
    Returns:
        List[str]: 排序后的图像文件名列表
    """
    fs = [f for f in os.listdir(video_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    fs.sort()
    return fs


def _iou_xyxy(a, b):
    """
    计算两个边界框的 IoU (Intersection over Union)
    
    Args:
        a: 边界框 A，格式为 [x0, y0, x1, y1]
        b: 边界框 B，格式为 [x0, y0, x1, y1]
        
    Returns:
        float: IoU 值，范围 [0, 1]
    """
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    iw, ih = max(0, ix1 - ix0), max(0, iy1 - iy0)
    inter = iw * ih
    union = max(1e-6, (ax1-ax0)*(ay1-ay0) + (bx1-bx0)*(by1-by0) - inter)
    return inter / union


def _valid_region_from_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """
    从 BGR 图像中提取有效区域掩码
    
    Args:
        img_bgr (np.ndarray): BGR 格式的输入图像
        
    Returns:
        np.ndarray: 有效区域的布尔掩码
    """
    return (img_bgr.mean(axis=2) > 1)


def _solidify_mask(mask_bool: np.ndarray,
                   close_kernel_size: int = 7,
                   close_iterations: int = 1,
                   fill_holes: bool = True) -> np.ndarray:
    """
    对二值掩码做简单的“实心化”后处理。

    - 使用形态学闭运算填补小孔洞、断裂
    - 可选：通过 flood-fill 填充内部孔洞

    Args:
        mask_bool: 输入布尔掩码 (H, W)
        close_kernel_size: 闭运算核尺寸（建议奇数）
        close_iterations: 闭运算迭代次数
        fill_holes: 是否填充孔洞

    Returns:
        np.ndarray: 处理后的布尔掩码 (H, W)
    """
    if mask_bool.dtype != np.bool_:
        mask_bool = mask_bool.astype(bool)

    # 形态学闭运算
    k = int(max(1, close_kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = (mask_bool.astype(np.uint8) * 255)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=int(max(1, close_iterations)))

    if fill_holes:
        # 经典 flood-fill 填洞：从边界泛洪得到外部，再取反并与原掩码合并
        h, w = m.shape[:2]
        flood = m.copy()
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)
        m = cv2.bitwise_or(m, holes)

    return (m > 127)

def run_sam_for_object(obj_dir: str,
                       out_dir_name: str = "sam_mask",
                       device: str = "cuda",
                       model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                       ckpt_path: str = "/root/csz/code/sam2/checkpoints/sam2.1_hiera_large.pt",
                       apply_roi: bool = True,
                       logit_threshold: float = -0.2,
                       roi_penalty: float = 6.0,
                       post_close_kernel: int = 7,
                       post_close_iter: int = 1,
                       post_fill_holes: bool = True) -> bool:
    """
    使用 SAM2 对指定对象进行视频分割
    
    该函数执行以下步骤：
    1. 加载对象信息和视频帧
    2. 初始化 SAM2 视频预测器
    3. 基于先验掩码或边界框选择目标对象
    4. 执行视频分割传播
    5. 应用 ROI 约束（可选）
    6. 保存分割掩码结果
    
    Args:
        obj_dir (str): 对象目录路径，包含以下结构：
            - info.json: 对象信息文件，包含边界框等元数据
            - raw_jpg/ 或 wide/: 视频帧目录
            - mask/: 先验掩码目录（可选）
        out_dir_name (str, optional): 输出目录名称。默认为 "d_818_geo_fused_masks"
        device (str, optional): 计算设备。默认为 "cuda"
        model_cfg (str, optional): SAM2 模型配置文件路径
        ckpt_path (str, optional): SAM2 模型检查点文件路径
        apply_roi (bool, optional): 是否应用 ROI 约束。默认为 True
        logit_threshold (float, optional): logits 二值阈值。越小越“宽松”。默认 -0.2。
        roi_penalty (float, optional): ROI 外 logits 惩罚强度。默认 6.0（原先为 10.0）。
        post_close_kernel (int, optional): 后处理闭运算核大小。默认 7。
        post_close_iter (int, optional): 闭运算迭代次数。默认 1。
        post_fill_holes (bool, optional): 是否填充孔洞。默认 True。
        
    Returns:
        bool: 处理成功返回 True，失败返回 False
        
    输出文件：
        在 obj_dir/{out_dir_name}/ 目录下生成分割掩码文件：
        - {frame_stem}.png: 每帧对应的二值掩码图像（0-255）
        
    注意：
        - 需要 info.json 文件存在且包含有效的对象信息
        - 视频帧目录优先使用 raw_jpg，不存在时使用 wide
        - 如果存在先验掩码，会基于 IoU 选择最匹配的目标对象
        - ROI 约束可以提高分割精度，但需要先验掩码支持
    """

    
    # 解析过滤结果 JSON（位于原始 <scenes_root>/<scene>/ca1m_filter.json）以确定每个对象的起始 timestamp
    # 兼容 by_obj_id/scenes 与 by_obj_id/train_scenes 两种组织结构
    scene_dir = os.path.dirname(obj_dir)
    ca1m_filter_json_path = os.path.join(scene_dir, "ca1m_filter.json")
    candidates = [ca1m_filter_json_path]
    if "by_obj_id/scenes" in ca1m_filter_json_path:
        candidates.append(ca1m_filter_json_path.replace("by_obj_id/scenes", "scenes"))
    if "by_obj_id/train_scenes" in ca1m_filter_json_path:
        candidates.append(ca1m_filter_json_path.replace("by_obj_id/train_scenes", "train_scenes"))
    # 选择第一个存在的路径
    for _p in candidates:
        if os.path.exists(_p):
            ca1m_filter_json_path = _p
            break
    



    logger = get_logger("stage_sam")
    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        logger.warning("skip, missing info.json", extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
        return False

    with open(info_path, "r") as f:
        info_list = json.load(f)

    # 图像目录优先 raw_jpg
    rgb_dir = os.path.join(obj_dir, "raw_jpg")
    if not os.path.isdir(rgb_dir):
        rgb_dir = os.path.join(obj_dir, "wide")
    frames = _sorted_frames(rgb_dir)
    if len(frames) == 0:
        logger.warning("skip, no frames in %s", rgb_dir, extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
        return False

    # 读取过滤结果，找到该对象的起始 timestamp
    obj_id = os.path.basename(obj_dir.rstrip('/'))
    start_timestamp: Optional[str] = None
    try:
        if os.path.exists(ca1m_filter_json_path):
            with open(ca1m_filter_json_path, "r") as f:
                flt = json.load(f)
            mob = flt.get("matched_objects_by_id") or {}
            cand_list = mob.get(obj_id)
            if isinstance(cand_list, list) and len(cand_list) > 0:
                # 选择 IoU 最大的条目作为起始点，若无 IoU 则按 prediction_score
                def _score(entry: Dict[str, Any]) -> float:
                    iou = float(entry.get("iou", -1.0) or -1.0)
                    if iou >= 0:
                        return iou
                    return float(entry.get("prediction_score", 0.0) or 0.0)
                best = max(cand_list, key=_score)
                start_timestamp = str(best.get("timestamp"))
    except Exception:
        start_timestamp = None

    # 将帧限制为从 start_timestamp 开始，若尾部不足 12 帧，则向前补齐，保证至少 12 帧（若总帧数>=12）
    frame_stems: List[str] = [os.path.splitext(f)[0] for f in frames]
    start_idx = 0
    if start_timestamp is not None and start_timestamp in frame_stems:
        start_idx = frame_stems.index(start_timestamp)
    tail_len = len(frames) - start_idx
    if tail_len >= 12:
        selected_frames = frames[start_idx:]
        selected_stems = frame_stems[start_idx:]
        init_idx_in_selected = 0
    else:
        need = max(0, 12 - tail_len)
        sel_start = max(0, start_idx - need)
        selected_frames = frames[sel_start:]
        selected_stems = frame_stems[sel_start:]
        init_idx_in_selected = start_idx - sel_start

    # 构建一个仅包含所选帧的临时目录，供 SAM 读取
    video_dir = rgb_dir
    tmp_sel_dir = os.path.join(obj_dir, "_sam_selected_frames")
    try:
        if os.path.isdir(tmp_sel_dir):
            shutil.rmtree(tmp_sel_dir)
        os.makedirs(tmp_sel_dir, exist_ok=True)
        for fname in selected_frames:
            src = os.path.join(rgb_dir, fname)
            dst = os.path.join(tmp_sel_dir, fname)
            try:
                os.symlink(src, dst)
            except Exception:
                shutil.copy2(src, dst)
        video_dir = tmp_sel_dir
        frames = selected_frames
        frame_stems = selected_stems
    except Exception:
        # 若构建失败，退回到完整目录（将对所有帧分割）
        video_dir = rgb_dir
        init_idx_in_selected = start_idx

    predictor = build_sam2_video_predictor(model_cfg, ckpt_path, device=device)
    logger.info("start frames=%d device=%s", len(frames), device, extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
    state = predictor.init_state(video_path=video_dir)
    predictor.reset_state(state)

    # 选择目标对象
    # 若有 priors/mask 的第0帧，按 IoU 选择最匹配 box
    prior_dir = os.path.join(obj_dir, "mask")
    target_idx = 0
    if os.path.isdir(prior_dir):
        first = frames[0]
        stem = os.path.splitext(first)[0]
        m0_path = os.path.join(prior_dir, f"{stem}.png")
        if os.path.exists(m0_path):
            m0 = cv2.imread(m0_path, cv2.IMREAD_GRAYSCALE)
            if m0 is not None:
                # 对先验掩码做形态学修复并轻微膨胀，得到更稳定的初始 box
                try:
                    _m0_refined = _solidify_mask((m0 > 0))
                    _k = 3
                    if _k % 2 == 0:
                        _k += 1
                    _ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k, _k))
                    _m0_refined = cv2.dilate((_m0_refined.astype(np.uint8) * 255), _ker, iterations=1) > 127
                except Exception:
                    _m0_refined = (m0 > 0)
                ys, xs = np.nonzero(_m0_refined)
                if len(xs) > 0:
                    x0, x1 = int(xs.min()), int(xs.max())
                    y0, y1 = int(ys.min()), int(ys.max())
                    target_box = np.array([x0, y0, x1, y1], np.float32)
                    best_iou, best_idx = -1.0, 0
                    for i, rec in enumerate(info_list):
                        box = np.array(rec.get("box_2d_rend", [0, 0, 0, 0]), dtype=np.float32)
                        j = _iou_xyxy(target_box, box)
                        if j > best_iou:
                            best_iou, best_idx = j, i
                    target_idx = best_idx

    # 尝试根据过滤起始 timestamp 对应的记录选择 box
    rec0 = info_list[target_idx]
    if start_timestamp is not None:
        for rec in info_list:
            try:
                if str(rec.get("timestamp")) == str(start_timestamp):
                    rec0 = rec
                    break
            except Exception:
                pass
    box = np.array(rec0.get("box_2d_rend", [0, 0, 1, 1]), dtype=np.float32)
    logger.info("selected target_idx=%d box=%s", int(target_idx), np.array2string(box, precision=1), extra={"obj": os.path.basename(obj_dir), "stage": "sam"})

    _ = predictor.add_new_points_or_box(
        inference_state=state,
        frame_idx=int(init_idx_in_selected),
        obj_id=0,
        box=box
    )

    # 传播并保存
    video_segments: Dict[int, Dict[int, np.ndarray]] = {}
    for out_fidx, out_oids, out_logits in predictor.propagate_in_video(state):
        # 构造 ROI（若有 mask，则使用；否则全图）
        H = out_logits[0].shape[-2]
        W = out_logits[0].shape[-1]
        roi = None
        if apply_roi and os.path.isdir(prior_dir):
            f = frames[out_fidx]
            stem = os.path.splitext(f)[0]
            mp = os.path.join(prior_dir, f"{stem}.png")
            mm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if mm is not None:
                # 将 prior 掩码先调整到当前帧图片大小，再确保与 logits 尺寸一致
                try:
                    img_path = os.path.join(video_dir, f)
                    img0 = cv2.imread(img_path, cv2.IMREAD_COLOR)
                    if img0 is not None:
                        ih, iw = img0.shape[:2]
                        if (mm.shape[0] != ih) or (mm.shape[1] != iw):
                            mm = cv2.resize(mm, (iw, ih), interpolation=cv2.INTER_NEAREST)
                except Exception:
                    pass
                if (mm.shape[0] != H) or (mm.shape[1] != W):
                    mm = cv2.resize(mm, (W, H), interpolation=cv2.INTER_NEAREST)
                # 形态学修复 + 轻微膨胀，得到更稳健的 ROI
                try:
                    _m = _solidify_mask((mm > 0))
                    _k = 3
                    if _k % 2 == 0:
                        _k += 1
                    _ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k, _k))
                    _m = cv2.dilate((_m.astype(np.uint8) * 255), _ker, iterations=1) > 127
                    roi = _m
                except Exception:
                    roi = (mm > 0)
        if roi is None:
            roi = np.ones((H, W), dtype=bool)

        for k, oid in enumerate(out_oids):
            if oid != 0:
                continue
            logits = out_logits[k]
            if logits.ndim == 3:
                logits = logits.squeeze(0)
            # ROI 外减小 logits
            logits = logits.clone()
            roi_t = torch.from_numpy(roi).to(logits.device, dtype=torch.bool)
            logits[~roi_t] -= float(roi_penalty)
            mask = (logits > float(logit_threshold)).detach().cpu().numpy().astype(bool)
            # 后处理：实心化
            mask = _solidify_mask(
                mask,
                close_kernel_size=int(post_close_kernel),
                close_iterations=int(post_close_iter),
                fill_holes=bool(post_fill_holes),
            )
            video_segments.setdefault(out_fidx, {})[0] = mask
        if out_fidx % 20 == 0:
            logger.info("propagate fidx=%d/%d", int(out_fidx), int(len(frames)), extra={"obj": os.path.basename(obj_dir), "stage": "sam"})

    out_dir = os.path.join(obj_dir, out_dir_name)
    ensure_dir(out_dir)
    for fidx, d in video_segments.items():
        if 0 not in d:
            continue
        fname = os.path.splitext(frames[fidx])[0] + ".png"
        cv2.imwrite(os.path.join(out_dir, fname), (d[0].astype(np.uint8) * 255))

    # 清理临时目录
    try:
        if os.path.isdir(tmp_sel_dir):
            shutil.rmtree(tmp_sel_dir)
    except Exception:
        pass

    logger.info("done out_dir=%s", out_dir, extra={"obj": os.path.basename(obj_dir), "stage": "sam"})
    return True


def run_sam_for_scene(scene_dir: str,
                      out_dir_name: str = "sam_mask",
                      device: str = "cuda") -> bool:
    """
    为单个场景中的所有对象运行 SAM 分割。
    
    Args:
        scene_dir: 场景目录路径（包含若干 obj 目录）
        out_dir_name: 输出子目录名
        device: 计算设备（"cuda" 或 "cpu"）
    Returns:
        bool: 若至少一个对象成功处理则返回 True
    """
    logger = get_logger("stage_sam")
    scene_name = os.path.basename(scene_dir.rstrip('/'))
    logger.info("start scene=%s", scene_name, extra={"stage": "sam", "scene": scene_name})
    if not os.path.isdir(scene_dir):
        logger.warning("skip non-directory scene: %s", scene_dir, extra={"stage": "sam", "scene": scene_name})
        return False
    try:
        obj_ids = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
        obj_ids.sort()
    except Exception as e:
        logger.error("list objects failed scene=%s err=%s", scene_dir, str(e), extra={"stage": "sam", "scene": scene_name})
        return False
    success_any = False
    for obj_id in obj_ids:
        obj_dir = os.path.join(scene_dir, obj_id)
        try:
            ok = run_sam_for_object(obj_dir=obj_dir, out_dir_name=out_dir_name, device=device)
            success_any = success_any or bool(ok)
        except Exception as e:
            logger.warning("object failed: %s err=%s", obj_dir, str(e), extra={"stage": "sam", "scene": scene_name, "obj": obj_id})
    logger.info("scene done=%s any_success=%s", scene_name, str(success_any), extra={"stage": "sam", "scene": scene_name})
    return success_any


def run_sam_for_scenes_sharded(scenes_dir: str,
                               host_index: int,
                               total_hosts: int,
                               out_dir_name: str = "sam_mask",
                               device: str = "cuda") -> bool:
    """
    多主机分片处理 SAM（按场景维度轮询分片）。
    
    Args:
        scenes_dir: 场景根目录
        host_index: 当前主机索引（0-based）
        total_hosts: 主机总数
        out_dir_name: 输出子目录名
        device: 计算设备
    Returns:
        bool: 至少一个场景成功则返回 True
    """
    logger = get_logger("stage_sam")
    try:
        all_scenes = [d for d in os.listdir(scenes_dir) if os.path.isdir(os.path.join(scenes_dir, d))]
        all_scenes.sort()
    except Exception as e:
        logger.error("list scenes failed: %s", str(e), extra={"stage": "sam"})
        return False
    shard = all_scenes[host_index::total_hosts] if total_hosts and total_hosts > 1 else all_scenes
    success_any = False
    for scene in shard:
        ok = run_sam_for_scene(os.path.join(scenes_dir, scene), out_dir_name=out_dir_name, device=device)
        success_any = success_any or bool(ok)
    return success_any
