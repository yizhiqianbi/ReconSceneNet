#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
多 GPU 并行流水线：PCD -> PRIORS(mask) -> SAM 分割

按对象目录粒度并行：每块 GPU 运行一个子进程，串行处理分配到的对象列表。

依赖：
  - torch (用于检测 GPU 与 SAM 推理)
  - open3d, cv2, numpy

用法示例：
  python pipeline.py \
    --base_dir /root/autodl-tmp/hubin/ml-cubifyanything/data/organize_with_objid \
    --stages pcd,priors,sam \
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

from utils import get_logger
import subprocess
import warnings

# 本包内阶段实现
# 注意：避免在主进程中过早导入可能触发 CUDA 初始化的模块（如 stage_sam/torch）。
# 这些导入将被延迟到 worker 内，根据阶段按需导入。

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="多GPU对象级分割流水线")
    p.add_argument("--base_dir", type=str, required=False,
                   default="/root/autodl-tmp/hubin/ml-cubifyanything/data/organize_with_objid",
                   help="对象根目录")
    p.add_argument("--stages", type=str, default="extract,pcd,priors,sam",
                   help="逗号分隔阶段：extract,pcd,priors,sam")
    p.add_argument("--gpus", type=str, default=None,
                   help="使用的GPU列表，如 0,1,2；默认使用全部可见GPU或CPU模式")
    p.add_argument("--obj_ids", type=str, default=None,
                   help="只处理这些对象ID（逗号分隔）；默认处理base_dir下全部")
    p.add_argument("--max_depth", type=float, default=10.0, help="PCD阶段最大深度(米)")
    p.add_argument("--priors_radius", type=int, default=2, help="先验投影mask圆半径(px)")
    p.add_argument("--priors_box_scale", type=float, default=1.0, help="ROI box缩放（1.0=不变）")
    p.add_argument("--skip_existing", action="store_true", help="跳过已存在输出")
    return p.parse_args()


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


def worker(gpu_idx: int | None, obj_ids: List[str], args: argparse.Namespace) -> None:
    logger = get_logger("worker")
    if gpu_idx is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
        device = "cuda"
        extra = {"gpu": str(gpu_idx)}
        logger.info("spawn on GPU=%s objects=%d", str(gpu_idx), int(len(obj_ids)), extra=extra)
    else:
        device = "cpu"
        extra = {"gpu": "CPU"}
        logger.info("spawn on CPU objects=%d", int(len(obj_ids)), extra=extra)

    stages = [s.strip() for s in args.stages.split(',') if s.strip()]

    # 延迟导入阶段实现，确保在设置 CUDA_VISIBLE_DEVICES 之后，并只在子进程中
    from stage_pcd import run_pcd_for_object
    from stage_priors import run_priors_for_object
    run_sam = None
    run_extract = None
    if "extract" in stages:
        from stage_extract import run_extract_all as _run_extract_all
        run_extract = _run_extract_all
    if "sam" in stages:
        # 延迟导入可能触发 CUDA 初始化的依赖
        from stage_sam import run_sam_for_object as _run_sam_for_object
        run_sam = _run_sam_for_object

    for obj_id in obj_ids:
        obj_dir = os.path.join(args.base_dir, obj_id)
        if not os.path.isdir(obj_dir):
            continue
        extra.update({"obj": obj_id, "stage": "pipeline"})
        logger.info("start stages=%s", ",".join(stages), extra=extra)

        # 提取阶段：将 scene -> organize_with_objid 的对象目录
        if "extract" in stages and run_extract is not None:
            # 这里假设 base_dir 已经是对象目录；若用户想从 scene 目录构建，则传 --extract_src
            # 为向后兼容，若检测到 base_dir 下包含 .gt/.wide 模式，则判定为 scene_root
            base_entries = os.listdir(args.base_dir)
            looks_scene = any(name.endswith('.gt') or name.endswith('.wide') for name in base_entries)
            if looks_scene:
                out_dir = args.base_dir + "_organize"
                os.makedirs(out_dir, exist_ok=True)
                run_extract_all = run_extract
                # 整个 scenes_root -> out_dir
                run_extract_all(args.base_dir, out_dir, scenes=None, workers=4)
                # 将 base_dir 切换到新生成的对象目录
                args.base_dir = out_dir
                logger.info("extract switched base_dir=%s", args.base_dir, extra=extra)

        if "pcd" in stages:
            ok = run_pcd_for_object(obj_dir, obj_id, max_depth_m=args.max_depth, skip_existing=args.skip_existing)
            if not ok:
                logger.warning("pcd failed", extra={"gpu": extra.get("gpu", "-"), "obj": obj_id, "stage": "pcd"})

        if "priors" in stages:
            ok = run_priors_for_object(obj_dir, obj_id, radius_px=args.priors_radius,
                                       box_scale=args.priors_box_scale, skip_existing=args.skip_existing)
            if not ok:
                logger.warning("priors failed", extra={"gpu": extra.get("gpu", "-"), "obj": obj_id, "stage": "priors"})

        if "sam" in stages and run_sam is not None:
            ok = run_sam(obj_dir, out_dir_name="d_818_geo_fused_masks", device=device)
            if not ok:
                logger.warning("sam failed", extra={"gpu": extra.get("gpu", "-"), "obj": obj_id, "stage": "sam"})
        logger.info("done", extra=extra)


def main() -> None:
    args = parse_args()
    logger = get_logger("pipeline")
    try:
        mp.set_start_method("spawn", force=True)
    except RuntimeError:
        # 已经在 Jupyter/其他上下文中设置过 start_method
        pass

    # 对象列表
    if args.obj_ids:
        obj_ids = [x.strip() for x in args.obj_ids.split(',') if x.strip()]
    else:
        obj_ids = [d for d in os.listdir(args.base_dir) if os.path.isdir(os.path.join(args.base_dir, d))]
        obj_ids.sort()
    logger.info("total objects=%d base_dir=%s", int(len(obj_ids)), args.base_dir)

    # GPU 列表
    if args.gpus is not None and len(str(args.gpus).strip()) > 0:
        gpus = [int(x) for x in str(args.gpus).split(',') if x.strip()]
    else:
        # 避免在无 GPU 环境调用 device_count 触发警告
        gpus = detect_gpus_safely()

    num_workers = max(1, len(gpus))
    chunks = split_chunks(obj_ids, num_workers)
    logger.info("workers=%d gpus=%s", int(num_workers), ",".join([str(x) for x in gpus]) if len(gpus) else "CPU")

    procs: List[mp.Process] = []
    if num_workers == 1:
        gpu_idx = gpus[0] if len(gpus) > 0 else None
        worker(gpu_idx, chunks[0] if len(chunks) > 0 else [], args)
        return

    for i in range(num_workers):
        gpu_idx = gpus[i] if i < len(gpus) else None
        ch = chunks[i] if i < len(chunks) else []
        p = mp.Process(target=worker, args=(gpu_idx, ch, args))
        p.start()
        procs.append(p)

    for p in procs:
        p.join()


if __name__ == "__main__":
    main()


