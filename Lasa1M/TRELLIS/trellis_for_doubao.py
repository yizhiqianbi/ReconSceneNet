import argparse
import multiprocessing as mp
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence

import imageio
import torch
from PIL import Image
from trellis.pipelines import TrellisImageTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils

# os.environ['ATTN_BACKEND'] = 'xformers'   # Can be 'flash-attn' or 'xformers', default is 'flash-attn'
os.environ['SPCONV_ALGO'] = 'native'        # Can be 'native' or 'auto', default is 'auto'.
                                            # 'auto' is faster but will do benchmarking at the beginning.
                                            # Recommended to set to 'native' if run only once.

BASE_RESULTS_DIR = Path("/root/csz/public-data/CA-1M/by_obj_id/extract_complete_results")
OUTPUT_DIR_NAME = "output_trellis_imgen"
GAUSSIAN_VIDEO_NAME = "gaussian_color.mp4"
RADIANCE_VIDEO_NAME = "radiance_field_color.mp4"
MESH_VIDEO_NAME = "mesh_normal.mp4"
GLB_NAME = "model.glb"
PLY_NAME = "model.ply"
DEFAULT_SEED = 1
DEFAULT_MODEL_ID = "microsoft/TRELLIS-image-large"
DEFAULT_DEVICE = "cuda"
DEFAULT_MESH_SIMPLIFY = 0.95
DEFAULT_TEXTURE_SIZE = 1024


@dataclass(frozen=True)
class TrellisTask:
    scene_dir: Path
    object_dir: Path
    image_path: Path


def iter_available_images(base_dir: Path) -> Iterator[TrellisTask]:
    """Yield a task for every object that has result_01.png."""
    if not base_dir.exists():
        raise FileNotFoundError(f"Base directory does not exist: {base_dir}")

    for scene_dir in sorted(p for p in base_dir.iterdir() if p.is_dir()):
        for object_dir in sorted(p for p in scene_dir.iterdir() if p.is_dir()):
            image_path = object_dir / "result_01.png"
            if image_path.is_file():
                yield TrellisTask(scene_dir=scene_dir, object_dir=object_dir, image_path=image_path)


def ensure_output_dir(object_dir: Path, output_dir_name: str = OUTPUT_DIR_NAME) -> Path:
    output_dir = object_dir / output_dir_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def outputs_exist(
    output_dir: Path,
    glb_name: str = GLB_NAME,
    ply_name: str = PLY_NAME,
) -> bool:
    """Skip processing when core assets already exist."""
    glb_path = output_dir / glb_name
    ply_path = output_dir / ply_name
    return glb_path.exists() and ply_path.exists()


def load_pipeline(model_id: str = DEFAULT_MODEL_ID, device: str = DEFAULT_DEVICE) -> TrellisImageTo3DPipeline:
    pipeline = TrellisImageTo3DPipeline.from_pretrained(model_id)
    device_lower = device.lower()
    if device_lower.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but not available.")
        pipeline = pipeline.cuda()
    else:
        pipeline = pipeline.to(device_lower)
    return pipeline


def process_image(
    pipeline: TrellisImageTo3DPipeline,
    image_path: Path,
    output_dir: Path,
    seed: int,
    gaussian_video_name: str = GAUSSIAN_VIDEO_NAME,
    radiance_video_name: str = RADIANCE_VIDEO_NAME,
    mesh_video_name: str = MESH_VIDEO_NAME,
    glb_name: str = GLB_NAME,
    ply_name: str = PLY_NAME,
    mesh_simplify: float = DEFAULT_MESH_SIMPLIFY,
    texture_size: int = DEFAULT_TEXTURE_SIZE,
) -> None:
    print(f"[PID {os.getpid()}] Processing {image_path}")
    with Image.open(image_path) as image:
        image = image.convert("RGB")
        outputs = pipeline.run(image, seed=seed)

    gaussian = outputs["gaussian"][0]
    radiance_field = outputs["radiance_field"][0]
    mesh = outputs["mesh"][0]

    gaussian_video = render_utils.render_video(gaussian)["color"]
    imageio.mimsave(
        (output_dir / gaussian_video_name).as_posix(),
        gaussian_video,
        fps=30,
    )

    radiance_video = render_utils.render_video(radiance_field)["color"]
    imageio.mimsave(
        (output_dir / radiance_video_name).as_posix(),
        radiance_video,
        fps=30,
    )

    mesh_video = render_utils.render_video(mesh)["normal"]
    imageio.mimsave(
        (output_dir / mesh_video_name).as_posix(),
        mesh_video,
        fps=30,
    )

    glb = postprocessing_utils.to_glb(
        gaussian,
        mesh,
        simplify=mesh_simplify,
        texture_size=texture_size,
    )
    glb.export((output_dir / glb_name).as_posix())

    gaussian.save_ply((output_dir / ply_name).as_posix())


def shard_tasks(tasks: Sequence[TrellisTask], num_shards: int) -> List[List[TrellisTask]]:
    if num_shards <= 0:
        return [list(tasks)]
    shards: List[List[TrellisTask]] = [[] for _ in range(num_shards)]
    for idx, task in enumerate(tasks):
        shards[idx % num_shards].append(task)
    return shards


def parse_gpu_list(value: str | Sequence[int] | None) -> List[int]:
    if value is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required but no GPU is available.")
        return list(range(torch.cuda.device_count()))
    if isinstance(value, str):
        return [int(token) for token in value.split(",") if token.strip() != ""]
    return [int(token) for token in value]


def worker_main(
    gpu_rank: int,
    tasks: Sequence[TrellisTask],
    seed: int,
    result_queue: mp.Queue,
    output_dir_name: str,
    gaussian_video_name: str,
    radiance_video_name: str,
    mesh_video_name: str,
    glb_name: str,
    ply_name: str,
    mesh_simplify: float,
    texture_size: int,
    model_id: str,
    device: str,
    cuda_visible_devices: str | None = None,
) -> None:
    use_cuda = device.lower().startswith("cuda")
    if cuda_visible_devices is not None and use_cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices
        torch.cuda.set_device(0)
    elif use_cuda:
        torch.cuda.set_device(gpu_rank)
    processed = 0
    failed = 0
    try:
        pipeline = load_pipeline(model_id=model_id, device=device)
        for local_idx, task in enumerate(tasks):
            output_dir = ensure_output_dir(task.object_dir, output_dir_name=output_dir_name)
            try:
                process_image(
                    pipeline,
                    task.image_path,
                    output_dir,
                    seed=seed + local_idx,
                    gaussian_video_name=gaussian_video_name,
                    radiance_video_name=radiance_video_name,
                    mesh_video_name=mesh_video_name,
                    glb_name=glb_name,
                    ply_name=ply_name,
                    mesh_simplify=mesh_simplify,
                    texture_size=texture_size,
                )
                processed += 1
            except Exception as exc:  # pylint: disable=broad-except
                failed += 1
                print(f"[GPU {cuda_visible_devices or gpu_rank}] Failed processing {task.image_path}: {exc}")
    finally:
        result_queue.put({"gpu": cuda_visible_devices or gpu_rank, "processed": processed, "failed": failed})


def run_trellis_for_doubao(
    base_dir: Path | str = BASE_RESULTS_DIR,
    gpus: Sequence[int] | str | None = None,
    base_seed: int = DEFAULT_SEED,
    max_tasks: int | None = None,
    output_dir_name: str = OUTPUT_DIR_NAME,
    gaussian_video_name: str = GAUSSIAN_VIDEO_NAME,
    radiance_video_name: str = RADIANCE_VIDEO_NAME,
    mesh_video_name: str = MESH_VIDEO_NAME,
    glb_name: str = GLB_NAME,
    ply_name: str = PLY_NAME,
    mesh_simplify: float = DEFAULT_MESH_SIMPLIFY,
    texture_size: int = DEFAULT_TEXTURE_SIZE,
    skip_existing: bool = True,
    host_index: int | None = None,
    total_hosts: int | None = None,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = DEFAULT_DEVICE,
) -> dict:
    base_path = Path(base_dir)
    if mp.get_start_method(allow_none=True) != "spawn":
        mp.set_start_method("spawn", force=True)
    gpu_ids = parse_gpu_list(gpus)
    if not gpu_ids:
        raise RuntimeError("No GPU ids provided.")

    all_tasks = list(iter_available_images(base_path))
    if total_hosts is not None and host_index is not None and total_hosts > 1:
        all_tasks = all_tasks[host_index::total_hosts]

    tasks_to_run: List[TrellisTask] = []
    skipped = 0
    for task in all_tasks:
        output_dir = task.object_dir / output_dir_name
        if skip_existing and outputs_exist(output_dir, glb_name=glb_name, ply_name=ply_name):
            skipped += 1
        else:
            tasks_to_run.append(task)

    if max_tasks is not None:
        tasks_to_run = tasks_to_run[: max_tasks]

    if not tasks_to_run:
        print(f"No tasks to run. Skipped {skipped} entries.")
        return {"processed": 0, "failed": 0, "skipped": skipped, "total": 0, "gpus": gpu_ids}

    shards = shard_tasks(tasks_to_run, len(gpu_ids))
    result_queue: mp.Queue = mp.Queue()
    processes: List[mp.Process] = []
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible_tokens = (
        [token.strip() for token in visible_devices.split(",") if token.strip()]
        if visible_devices
        else None
    )

    for gpu_rank, (gpu_id, shard) in enumerate(zip(gpu_ids, shards)):
        if not shard:
            continue
        cuda_visible = None
        if not visible_tokens:
            cuda_visible = str(gpu_id)
        else:
            if 0 <= gpu_id < len(visible_tokens):
                cuda_visible = visible_tokens[gpu_id]
            else:
                raise RuntimeError(
                    f"Requested GPU id {gpu_id} is not within visible range {visible_tokens}."
                )
        proc = mp.Process(
            target=worker_main,
            args=(
                gpu_rank,
                shard,
                base_seed,
                result_queue,
                output_dir_name,
                gaussian_video_name,
                radiance_video_name,
                mesh_video_name,
                glb_name,
                ply_name,
                mesh_simplify,
                texture_size,
                model_id,
                device,
                cuda_visible,
            ),
            daemon=False,
        )
        proc.start()
        processes.append(proc)

    processed = 0
    failed = 0
    for proc in processes:
        proc.join()

    for _ in processes:
        stats = result_queue.get()
        processed += stats.get("processed", 0)
        failed += stats.get("failed", 0)

    summary = {
        "processed": processed,
        "failed": failed,
        "skipped": skipped,
        "total": len(tasks_to_run),
        "gpus": gpu_ids,
    }
    print(
        "Finished processing "
        f"{processed} objects (skipped {skipped}, failed {failed}, total {len(tasks_to_run)})."
    )
    return summary


def parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TRELLIS image-to-3D pipeline over CA-1M dataset.")
    parser.add_argument(
        "--base-dir",
        type=str,
        default=str(BASE_RESULTS_DIR),
        help="Root directory containing per-object results.",
    )
    parser.add_argument(
        "--output-subdir",
        type=str,
        default=OUTPUT_DIR_NAME,
        help="Output directory name created under each object directory.",
    )
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma-separated GPU ids to use (default: all visible GPUs).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=DEFAULT_SEED,
        help="Base seed used for deterministic runs across workers.",
    )
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=None,
        help="Optionally limit the number of tasks processed in total (for debugging).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip objects whose outputs already exist.",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_false",
        dest="skip_existing",
        help="Process objects even if outputs already exist.",
    )
    parser.add_argument(
        "--host-index",
        type=int,
        default=None,
        help="Shard index when running across multiple hosts.",
    )
    parser.add_argument(
        "--total-hosts",
        type=int,
        default=None,
        help="Total number of hosts participating.",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=DEFAULT_MODEL_ID,
        help="Trellis model identifier.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=DEFAULT_DEVICE,
        help="Torch device to load the model onto.",
    )
    parser.add_argument(
        "--mesh-simplify",
        type=float,
        default=DEFAULT_MESH_SIMPLIFY,
        help="Mesh simplification ratio passed to post-processing.",
    )
    parser.add_argument(
        "--texture-size",
        type=int,
        default=DEFAULT_TEXTURE_SIZE,
        help="Texture resolution used for exported GLB assets.",
    )
    return parser.parse_args(argv)


def main(args: argparse.Namespace | None = None) -> None:
    if args is None:
        args = parse_args()

    if mp.get_start_method(allow_none=True) != "spawn":
        mp.set_start_method("spawn", force=True)

    run_trellis_for_doubao(
        base_dir=args.base_dir,
        gpus=args.gpus,
        base_seed=args.base_seed,
        max_tasks=args.max_tasks,
        output_dir_name=args.output_subdir,
        skip_existing=args.skip_existing,
        host_index=args.host_index,
        total_hosts=args.total_hosts,
        model_id=args.model_id,
        device=args.device,
        gaussian_video_name=GAUSSIAN_VIDEO_NAME,
        radiance_video_name=RADIANCE_VIDEO_NAME,
        mesh_video_name=MESH_VIDEO_NAME,
        glb_name=GLB_NAME,
        ply_name=PLY_NAME,
        mesh_simplify=args.mesh_simplify,
        texture_size=args.texture_size,
    )


if __name__ == "__main__":
    main()
