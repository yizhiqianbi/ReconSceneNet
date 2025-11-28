import os
import argparse
import math
from typing import List
import multiprocessing as mp

from utils import get_logger


def split_chunks(xs: List[str], n: int) -> List[List[str]]:
    """将列表按 n 约等分切片（GPU 分片策略）

    输入: xs 全部元素, n 分片数
    输出: 分片后的二维列表
    用途: 与 pipeline 相同的 GPU 分片策略
    """
    if n <= 1:
        return [xs]
    L = len(xs)
    sz = int(math.ceil(L / float(n)))
    return [xs[i:i+sz] for i in range(0, L, sz)]


def detect_gpus_safely() -> List[int]:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis is not None and vis.strip() == "":
        return []
    try:
        import subprocess
        res = subprocess.run(["nvidia-smi", "-L"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            return []
    except FileNotFoundError:
        return []
    try:
        import torch as _torch
        n = _torch.cuda.device_count()
        return list(range(n)) if n and n > 0 else []
    except Exception:
        return []


def vlm_worker(gpu_idx: int, scene_names: List[str], scenes_root: str, args: argparse.Namespace) -> None:
    """每 GPU 子进程，串行处理分配的 scene 列表

    输入: gpu_idx GPU 索引, scene_names 分配到该 GPU 的场景名列表, scenes_root 场景根, args 运行参数
    输出: 无
    用途: 与 pipeline 相同的分片执行模型评估
    """
    logger = get_logger("vlm_test_worker")
    if gpu_idx is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    extra = {"gpu": str(gpu_idx) if gpu_idx is not None else "cpu", "stage": "vlm_test"}
    logger.info("spawn on GPU=%s scenes=%d", str(gpu_idx), int(len(scene_names)), extra=extra)
    try:
        from PreProcess.ansible.stage_vlm import run_vlm_for_scene as _run_vlm_for_scene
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
                prompt_text=None,
            )
            logger.info("vlm scene done: %s", scene_path, extra={**extra, "scene": name})
        except Exception as e:
            logger.warning("vlm scene failed: %s error=%s", scene_path, str(e), extra={**extra, "scene": name})


def parse_args() -> argparse.Namespace:
    """解析命令行参数

    输入: 无
    输出: argparse.Namespace
    用途: 控制测试分片与模型配置
    """
    p = argparse.ArgumentParser()
    p.add_argument("--scenes_root", type=str, required=True, help="场景根目录")
    p.add_argument("--gpus", type=str, default=None, help="GPU 列表，如 0,1 或留空自动检测")
    p.add_argument("--host_index", type=int, default=0, help="当前主机索引(0-based)")
    p.add_argument("--total_hosts", type=int, default=1, help="总主机数")
    p.add_argument("--vlm_model_id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    p.add_argument("--vlm_device", type=str, default="cuda")
    p.add_argument("--vlm_out_dir_name", type=str, default="vlm_eval")
    return p.parse_args()


def main() -> None:
    """主入口：与 pipeline 一致的分片策略执行 VLM 评估测试

    输入: 无（命令行参数）
    输出: 无
    用途: 多机(主机索引) × 多 GPU(进程) 下的并行评估
    """
    args = parse_args()
    logger = get_logger("vlm_test")

    all_scenes = [d for d in os.listdir(args.scenes_root) if os.path.isdir(os.path.join(args.scenes_root, d))]
    all_scenes.sort()
    if args.total_hosts is not None and int(args.total_hosts) > 1:
        host_scenes = all_scenes[int(args.host_index)::int(args.total_hosts)]
    else:
        host_scenes = all_scenes
    logger.info("host shard scenes=%d (from total=%d)", int(len(host_scenes)), int(len(all_scenes)))

    if args.gpus is not None and len(str(args.gpus).strip()) > 0:
        gpus = [int(x) for x in str(args.gpus).split(',') if x.strip()]
    else:
        gpus = detect_gpus_safely()

    if len(gpus) > 0:
        chunks = split_chunks(host_scenes, len(gpus))
        procs: List[mp.Process] = []
        for i, gpu_idx in enumerate(gpus):
            subset = chunks[i] if i < len(chunks) else []
            p = mp.Process(target=vlm_worker, args=(gpu_idx, subset, args.scenes_root, args))
            p.start()
            procs.append(p)
        for p in procs:
            p.join()
    else:
        logger.warning("No GPUs detected; falling back to CPU serial execution")
        vlm_worker(gpu_idx=None, scene_names=host_scenes, scenes_root=args.scenes_root, args=args)


if __name__ == "__main__":
    main()