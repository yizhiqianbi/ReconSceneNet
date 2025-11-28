from __future__ import annotations

import argparse
import json
import os
import sys
import time
import multiprocessing as mp
import queue
from dataclasses import dataclass
from typing import Iterable, List, Optional

import imageio
import numpy as np
import torch
from PIL import Image, ImageFile

from pipeline_utils import ensure_dir, get_logger


# Ensure imported images with truncated metadata do not crash PIL
ImageFile.LOAD_TRUNCATED_IMAGES = True

# Allow importing the local TRELLIS package when running from the ansible folder
TRELLIS_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "TRELLIS"))
if TRELLIS_ROOT not in sys.path:
    sys.path.insert(0, TRELLIS_ROOT)


LOGGER = get_logger("stage_trellis")
MAX_SEED = np.iinfo(np.int32).max

_PIPELINE = None
_PIPELINE_CFG: dict[str, str] = {}


@dataclass
class ImageCandidate:
    path: str
    touches_border: bool
    boundary_pixels: int
    area: int
    bbox_margin: int
    width: int
    height: int


def init_trellis_pipeline_once(model_id: str = "microsoft/TRELLIS-image-large", device: str = "cuda") -> None:
    """Lazily initialize the TRELLIS pipeline on the requested device."""
    global _PIPELINE, _PIPELINE_CFG
    if _PIPELINE is not None:
        return

    os.environ.setdefault("SPCONV_ALGO", "native")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    LOGGER.info("Loading TRELLIS pipeline model_id=%s device=%s", model_id, device, extra={"stage": "trellis"})
    try:
        from trellis.pipelines import TrellisImageTo3DPipeline
    except Exception as exc:  # pragma: no cover - import error is fatal
        LOGGER.error("Failed to import TrellisImageTo3DPipeline: %s", str(exc), extra={"stage": "trellis"})
        raise

    pipeline = TrellisImageTo3DPipeline.from_pretrained(model_id)

    device_lower = device.lower()
    if device_lower.startswith("cuda"):
        if not torch.cuda.is_available():
            LOGGER.warning("CUDA requested but not available; falling back to CPU", extra={"stage": "trellis"})
            moved = pipeline.to("cpu")
            if moved is not None:
                pipeline = moved
            device_lower = "cpu"
        else:
            if ":" in device_lower:
                try:
                    torch.cuda.set_device(int(device_lower.split(":", 1)[1]))
                except ValueError:
                    pass
            moved = pipeline.cuda()
            if moved is not None:
                pipeline = moved
    else:
        moved = pipeline.to(device_lower)
        if moved is not None:
            pipeline = moved

    _PIPELINE = pipeline
    _PIPELINE_CFG = {"model_id": model_id, "device": device_lower}
    LOGGER.info("TRELLIS pipeline ready", extra={"stage": "trellis"})


def _foreground_mask(image: Image.Image, alpha_threshold: int) -> np.ndarray:
    """Return a binary mask (H, W) where True denotes foreground pixels."""
    arr = np.array(image)
    if arr.ndim == 3:
        rgb = arr[..., :3]
        mask = np.any(rgb > alpha_threshold, axis=2)
    else:
        mask = arr > alpha_threshold
    return mask


def _boundary_pixel_count(mask: np.ndarray) -> int:
    if mask.size == 0:
        return 0
    count = int(mask[0, :].sum() + mask[-1, :].sum() + mask[:, 0].sum() + mask[:, -1].sum())
    return count


def _mask_touches_border(mask: np.ndarray, safety_margin: int) -> bool:
    """True when the foreground touches the border within the given safety margin."""
    h, w = mask.shape
    if not np.any(mask):
        return True

    margin = max(0, int(safety_margin))
    if margin >= h or margin >= w:
        return True

    top = mask[: margin + 1, :].any()
    bottom = mask[h - margin - 1 :, :].any()
    left = mask[:, : margin + 1].any()
    right = mask[:, w - margin - 1 :].any()
    return bool(top or bottom or left or right)


def _bbox_margin(mask: np.ndarray) -> int:
    """Return the minimum distance of the foreground bbox to image edges."""
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return 0
    h, w = mask.shape
    min_x, max_x = xs.min(), xs.max()
    min_y, max_y = ys.min(), ys.max()
    return int(min(min_x, min_y, w - 1 - max_x, h - 1 - max_y))


def analyze_masked_images(image_paths: Iterable[str], alpha_threshold: int, safety_margin: int) -> List[ImageCandidate]:
    candidates: List[ImageCandidate] = []
    for path in image_paths:
        try:
            with Image.open(path) as img:
                img_rgba = img.convert("RGBA")
                mask = _foreground_mask(img_rgba, alpha_threshold)
                candidate = ImageCandidate(
                    path=path,
                    touches_border=_mask_touches_border(mask, safety_margin),
                    boundary_pixels=_boundary_pixel_count(mask),
                    area=int(mask.sum()),
                    bbox_margin=_bbox_margin(mask),
                    width=img_rgba.width,
                    height=img_rgba.height,
                )
                candidates.append(candidate)
        except Exception as exc:
            LOGGER.warning("Failed to analyze %s: %s", path, str(exc), extra={"stage": "trellis"})
    return candidates


def select_valid_candidates(
    candidates: List[ImageCandidate],
    min_images: int,
    max_images: int,
    max_boundary_pixels: int,
) -> List[ImageCandidate]:
    if min_images <= 0:
        min_images = 1

    viable = [c for c in candidates if c.area > 0]
    if not viable:
        return []

    boundary_limit = max_boundary_pixels if max_boundary_pixels >= 0 else None

    def primary_score(candidate: ImageCandidate) -> tuple[int, int, int]:
        return (candidate.boundary_pixels, -candidate.area, -candidate.bbox_margin)

    complete = [
        candidate
        for candidate in viable
        if not candidate.touches_border and (boundary_limit is None or candidate.boundary_pixels <= boundary_limit)
    ]
    complete.sort(key=primary_score)

    incomplete = [candidate for candidate in viable if candidate not in complete]
    incomplete.sort(key=lambda c: (c.touches_border, c.boundary_pixels, -c.area, -c.bbox_margin))

    prioritized = complete + incomplete
    if len(prioritized) < min_images:
        return []

    if max_images > 0:
        prioritized = prioritized[:max_images]
    return prioritized


def _relative_path(path: str, root: str) -> str:
    try:
        return os.path.relpath(path, root)
    except ValueError:
        return path


def render_and_save_assets(
    outputs: dict,
    out_dir: str,
    mesh_simplify: float,
    texture_size: int,
    video_frames: int,
    video_fps: int,
) -> dict:
    from trellis.utils import render_utils, postprocessing_utils

    gaussian = outputs["gaussian"][0]
    mesh = outputs["mesh"][0]

    ensure_dir(out_dir)
    video_path = os.path.join(out_dir, "sample.mp4")
    glb_path = os.path.join(out_dir, "sample.glb")
    ply_path = os.path.join(out_dir, "gaussian.ply")

    video_color = render_utils.render_video(gaussian, num_frames=video_frames)["color"]
    video_geo = render_utils.render_video(mesh, num_frames=video_frames)["normal"]
    frames = [np.concatenate([c, g], axis=1) for c, g in zip(video_color, video_geo)]
    imageio.mimsave(video_path, frames, fps=video_fps)

    glb = postprocessing_utils.to_glb(gaussian, mesh, simplify=mesh_simplify, texture_size=texture_size, verbose=False)
    glb.export(glb_path)

    gaussian.save_ply(ply_path)

    return {
        "video_path": video_path,
        "glb_path": glb_path,
        "gaussian_path": ply_path,
    }


def run_trellis_for_object(
    obj_dir: str,
    args: argparse.Namespace,
    scene_id: Optional[str] = None,
) -> bool:
    obj_id = os.path.basename(obj_dir.rstrip("/"))
    extra = {"stage": "trellis", "obj": obj_id}
    LOGGER.info("Processing object %s", obj_dir, extra=extra)

    mask_dir = os.path.join(obj_dir, args.mask_rel_path)
    if not os.path.isdir(mask_dir):
        LOGGER.warning("Skip %s: missing masked image dir %s", obj_dir, mask_dir, extra=extra)
        return False

    image_paths = [
        os.path.join(mask_dir, name)
        for name in sorted(os.listdir(mask_dir))
        if name.lower().endswith(".png")
    ]
    if not image_paths:
        LOGGER.warning("Skip %s: no PNG images found under %s", obj_dir, mask_dir, extra=extra)
        return False

    candidates = analyze_masked_images(
        image_paths=image_paths,
        alpha_threshold=args.alpha_threshold,
        safety_margin=args.edge_margin,
    )

    selected = select_valid_candidates(
        candidates,
        min_images=args.min_images,
        max_images=args.max_images,
        max_boundary_pixels=args.max_boundary_pixels,
    )

    if not selected:
        LOGGER.info(
            "Skip %s: only %d usable views (need >= %d)",
            obj_dir,
            len([c for c in candidates if not c.touches_border]),
            args.min_images,
            extra=extra,
        )
        return False

    boundary_limit = args.max_boundary_pixels if args.max_boundary_pixels >= 0 else None
    complete_selected = sum(
        1 for cand in selected if not cand.touches_border and (boundary_limit is None or cand.boundary_pixels <= boundary_limit)
    )
    fallback_selected = len(selected) - complete_selected
    if fallback_selected > 0:
        LOGGER.info(
            "Object %s uses %d fallback views (complete=%d, total_selected=%d)",
            obj_dir,
            fallback_selected,
            complete_selected,
            len(selected),
            extra=extra,
        )

    out_dir = os.path.join(obj_dir, args.output_subdir)
    outputs_exist = all(
        os.path.isfile(os.path.join(out_dir, fname))
        for fname in ("sample.glb", "sample.mp4", "gaussian.ply")
    )
    if args.skip_existing and outputs_exist:
        LOGGER.info("Skip %s: outputs already exist", obj_dir, extra=extra)
        return True

    init_trellis_pipeline_once(model_id=args.model_id, device=args.device)

    pipeline = _PIPELINE
    assert pipeline is not None

    seed_base = int(args.seed)
    seed = (seed_base + (abs(hash(obj_dir)) % MAX_SEED)) % MAX_SEED if args.seed_by_object else seed_base

    LOGGER.info(
        "Generating object %s with %d views (seed=%d)",
        obj_dir,
        len(selected),
        seed,
        extra=extra,
    )

    processed_images: List[Image.Image] = []
    selected_rel = []
    for candidate in selected:
        selected_rel.append(_relative_path(candidate.path, obj_dir))
        with Image.open(candidate.path) as img:
            processed = pipeline.preprocess_image(img.convert("RGBA"))
            processed_images.append(processed)

    outputs = pipeline.run_multi_image(
        processed_images,
        seed=seed,
        formats=["gaussian", "mesh"],
        preprocess_image=False,
        sparse_structure_sampler_params={
            "steps": args.ss_sampling_steps,
            "cfg_strength": args.ss_guidance_strength,
        },
        slat_sampler_params={
            "steps": args.slat_sampling_steps,
            "cfg_strength": args.slat_guidance_strength,
        },
        mode=args.multiimage_algo,
    )

    asset_paths = render_and_save_assets(
        outputs=outputs,
        out_dir=out_dir,
        mesh_simplify=args.mesh_simplify,
        texture_size=args.texture_size,
        video_frames=args.video_frames,
        video_fps=args.video_fps,
    )

    meta = {
        "scene_id": scene_id,
        "object_id": obj_id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": _PIPELINE_CFG.get("model_id"),
        "device": _PIPELINE_CFG.get("device"),
        "seed": seed,
        "views_total": len(image_paths),
        "views_selected": [candidate.path for candidate in selected],
        "views_selected_rel": selected_rel,
        "candidates": [
            {
                "path": cand.path,
                "touches_border": cand.touches_border,
                "boundary_pixels": cand.boundary_pixels,
                "area": cand.area,
                "bbox_margin": cand.bbox_margin,
                "width": cand.width,
                "height": cand.height,
            }
            for cand in candidates
        ],
        "outputs": asset_paths,
    }

    ensure_dir(out_dir)
    with open(os.path.join(out_dir, "trellis_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    LOGGER.info("Done %s", obj_dir, extra=extra)
    return True


def find_object_dirs(scene_dir: str, mask_rel_path: str, only_obj_ids: Optional[set[str]] = None) -> List[str]:
    obj_dirs: List[str] = []
    for name in sorted(os.listdir(scene_dir)):
        path = os.path.join(scene_dir, name)
        if not os.path.isdir(path):
            continue
        if only_obj_ids and name not in only_obj_ids:
            continue
        masked = os.path.join(path, mask_rel_path)
        if os.path.isdir(masked):
            obj_dirs.append(path)
    return obj_dirs


def run_trellis_for_scene(
    scene_dir: str,
    args: argparse.Namespace,
    only_obj_ids: Optional[set[str]] = None,
) -> dict:
    scene_id = os.path.basename(scene_dir.rstrip("/"))
    extra = {"stage": "trellis", "scene": scene_id}
    LOGGER.info("Scene start %s", scene_dir, extra=extra)

    if not os.path.isdir(scene_dir):
        LOGGER.warning("Skip scene %s: not a directory", scene_dir, extra=extra)
        return {"scene": scene_id, "success": 0, "failed": 0, "skipped": 0}

    obj_dirs = find_object_dirs(scene_dir, args.mask_rel_path, only_obj_ids)
    LOGGER.info("Scene %s found %d objects with masked images", scene_id, len(obj_dirs), extra=extra)

    success = 0
    skipped = 0
    failed = 0

    for index, obj_dir in enumerate(obj_dirs, 1):
        obj_extra = {**extra, "obj": os.path.basename(obj_dir)}
        LOGGER.info(
            "Scene %s processing object %d/%d",
            scene_id,
            index,
            len(obj_dirs),
            extra=obj_extra,
        )
        try:
            ok = run_trellis_for_object(obj_dir, args, scene_id=scene_id)
            if ok:
                success += 1
            else:
                skipped += 1
        except Exception as exc:  # pragma: no cover - runtime failure
            failed += 1
            LOGGER.error("Object %s failed: %s", obj_dir, str(exc), extra=obj_extra, exc_info=True)

    LOGGER.info(
        "Scene %s complete: %d success, %d skipped, %d failed",
        scene_id,
        success,
        skipped,
        failed,
        extra=extra,
    )
    return {"scene": scene_id, "success": success, "skipped": skipped, "failed": failed}


def parse_id_set(text: Optional[str]) -> Optional[set[str]]:
    if not text:
        return None
    ids = {item.strip() for item in str(text).split(",") if item.strip()}
    return ids or None


def list_scene_dirs(root: str) -> List[str]:
    scenes = [
        os.path.join(root, name)
        for name in sorted(os.listdir(root))
        if os.path.isdir(os.path.join(root, name))
    ]
    return scenes


def shard_list(items: List[str], host_index: int, total_hosts: int) -> List[str]:
    if total_hosts <= 1:
        return items
    return items[host_index::total_hosts]


def parse_gpu_list(spec: Optional[object]) -> List[int]:
    """Parse GPU specification (comma/space separated or sequence) into an int list."""
    if spec is None:
        return []
    if isinstance(spec, (list, tuple)):
        parsed: List[int] = []
        for value in spec:
            try:
                parsed.append(int(value))
            except (TypeError, ValueError):
                LOGGER.warning("Ignore invalid GPU id: %s", value, extra={"stage": "trellis"})
        return parsed

    text = str(spec).strip()
    if not text:
        return []

    parsed_ids: List[int] = []
    for token in text.replace(",", " ").split():
        token = token.strip()
        if not token:
            continue
        try:
            parsed_ids.append(int(token))
        except ValueError:
            LOGGER.warning("Ignore invalid GPU id: %s", token, extra={"stage": "trellis"})
    return parsed_ids


def split_into_chunks(items: List[str], num_chunks: int) -> List[List[str]]:
    """Split a list into num_chunks balanced slices."""
    if num_chunks <= 0:
        return [items]
    length = len(items)
    if length == 0:
        return [[] for _ in range(num_chunks)]
    base = length // num_chunks
    remainder = length % num_chunks
    chunks: List[List[str]] = []
    start = 0
    for idx in range(num_chunks):
        stop = start + base + (1 if idx < remainder else 0)
        chunks.append(items[start:stop])
        start = stop
    return chunks


def process_scene_batch(
    scene_dirs: List[str],
    args: argparse.Namespace,
    only_obj_ids: Optional[set[str]],
    worker_tag: Optional[str] = None,
) -> List[dict]:
    """Process a list of scenes sequentially and collect statistics."""
    summary: List[dict] = []
    processed_objects = 0
    max_objects = int(getattr(args, "max_objects", 0) or 0)
    log_extra = {"stage": "trellis"}
    if worker_tag is not None:
        log_extra["worker"] = worker_tag

    for scene_dir in scene_dirs:
        stats = run_trellis_for_scene(scene_dir, args, only_obj_ids=only_obj_ids)
        summary.append(stats)
        processed_objects += int(stats.get("success", 0))
        if max_objects > 0 and processed_objects >= max_objects:
            LOGGER.info(
                "Reached max_objects=%d limit; worker=%s stopping early",
                max_objects,
                worker_tag or "main",
                extra=log_extra,
            )
            break
    return summary


def _trellis_worker_entry(
    gpu_idx: int,
    scene_dirs: List[str],
    args_dict: dict,
    only_obj_ids: Optional[set[str]],
    result_queue: Optional[mp.Queue] = None,
) -> None:
    """Worker entry point for parallel Trellis processing."""
    worker_tag = f"gpu{gpu_idx}" if gpu_idx >= 0 else "cpu"
    log_extra = {"stage": "trellis", "worker": worker_tag}

    if not scene_dirs:
        LOGGER.info("Worker %s has no assigned scenes; exiting", worker_tag, extra=log_extra)
        if result_queue is not None:
            result_queue.put({"gpu": gpu_idx, "summary": []})
        return

    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    if gpu_idx >= 0:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)

    worker_args = argparse.Namespace(**args_dict)
    # Ensure multi-GPU workers always load onto their isolated GPU
    device = str(getattr(worker_args, "device", "cuda"))
    if device.lower().startswith("cuda"):
        worker_args.device = "cuda"
    else:
        worker_args.device = device

    try:
        init_trellis_pipeline_once(model_id=worker_args.model_id, device=worker_args.device)
    except Exception as exc:  # pragma: no cover
        LOGGER.error(
            "Worker %s failed to initialize TRELLIS pipeline: %s",
            worker_tag,
            str(exc),
            extra=log_extra,
        )
        if result_queue is not None:
            result_queue.put({"gpu": gpu_idx, "summary": []})
        return

    summary = process_scene_batch(scene_dirs, worker_args, only_obj_ids, worker_tag=worker_tag)
    LOGGER.info(
        "Worker %s processed %d scenes",
        worker_tag,
        len(summary),
        extra=log_extra,
    )

    if result_queue is not None:
        result_queue.put({"gpu": gpu_idx, "summary": summary})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Batch TRELLIS multi-image generation stage")
    parser.add_argument(
        "--scenes_dir",
        type=str,
        default="/root/csz/public-data/CA-1M/by_obj_id/train_scenes",
    )
    parser.add_argument("--scene_ids", type=str, default=None, help="Comma separated scene ids to process")
    parser.add_argument("--only_obj_ids", type=str, default=None, help="Comma separated object ids")
    parser.add_argument("--mask_rel_path", type=str, default="masked_image/sam_mask_sam2")
    parser.add_argument(
        "--output_subdir",
        type=str,
        default="output_trellis",
        help="Per-object subdirectory for TRELLIS artifacts.",
    )
    parser.add_argument("--min_images", type=int, default=3)
    parser.add_argument("--max_images", type=int, default=6)
    parser.add_argument("--alpha_threshold", type=int, default=8, help="Alpha lower bound for foreground detection")
    parser.add_argument("--edge_margin", type=int, default=1, help="Ignored border width in pixels")
    parser.add_argument("--max_boundary_pixels", type=int, default=0, help="Max allowed boundary foreground pixels")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seed_by_object", action="store_true", default=True, help="Offset seed by object hash")
    parser.add_argument("--ss_guidance_strength", type=float, default=7.5)
    parser.add_argument("--ss_sampling_steps", type=int, default=12)
    parser.add_argument("--slat_guidance_strength", type=float, default=3.0)
    parser.add_argument("--slat_sampling_steps", type=int, default=12)
    parser.add_argument("--multiimage_algo", type=str, choices=["stochastic", "multidiffusion"], default="stochastic")
    parser.add_argument("--mesh_simplify", type=float, default=0.90)
    parser.add_argument("--texture_size", type=int, default=1024)
    parser.add_argument("--video_frames", type=int, default=120)
    parser.add_argument("--video_fps", type=int, default=15)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_id", type=str, default="microsoft/TRELLIS-image-large")
    parser.add_argument("--max_scenes", type=int, default=0, help="Limit number of scenes for testing")
    parser.add_argument("--max_objects", type=int, default=0, help="Per-scene object cap for debugging")
    parser.add_argument("--host_index", type=int, default=0)
    parser.add_argument("--total_hosts", type=int, default=1)
    parser.add_argument(
        "--gpus",
        type=str,
        default=None,
        help="Comma or space separated GPU indices for parallel processing (e.g. '0,1,2,3')",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_images < args.min_images:
        LOGGER.warning(
            "max_images (%d) < min_images (%d); adjusting max_images",
            args.max_images,
            args.min_images,
            extra={"stage": "trellis"},
        )
        args.max_images = args.min_images
    LOGGER.info("stage_trellis start scenes_dir=%s", args.scenes_dir, extra={"stage": "trellis"})

    scenes_dir = os.path.expanduser(args.scenes_dir)
    if not os.path.isdir(scenes_dir):
        LOGGER.error("Scenes dir %s does not exist", scenes_dir, extra={"stage": "trellis"})
        sys.exit(1)

    scene_ids_filter = parse_id_set(args.scene_ids)
    selected_scenes = [
        s for s in list_scene_dirs(scenes_dir) if not scene_ids_filter or os.path.basename(s) in scene_ids_filter
    ]

    if args.max_scenes > 0:
        selected_scenes = selected_scenes[: args.max_scenes]

    selected_scenes = shard_list(selected_scenes, int(args.host_index or 0), int(args.total_hosts or 1))

    LOGGER.info(
        "Processing %d scenes on shard %d/%d",
        len(selected_scenes),
        args.host_index,
        args.total_hosts,
        extra={"stage": "trellis"},
    )

    only_obj_ids = parse_id_set(args.only_obj_ids)

    overall: List[dict] = []

    if not selected_scenes:
        LOGGER.info("No scenes to process after sharding and filtering", extra={"stage": "trellis"})
    else:
        gpu_list = parse_gpu_list(args.gpus)
        if gpu_list:
            LOGGER.info(
                "Launching TRELLIS workers on GPUs: %s",
                ",".join(str(g) for g in gpu_list),
                extra={"stage": "trellis"},
            )
            scene_chunks = split_into_chunks(selected_scenes, len(gpu_list))
            args_dict = vars(args).copy()
            result_queue: mp.Queue = mp.Queue()
            processes = []
            started = 0
            for idx, gpu_idx in enumerate(gpu_list):
                chunk = scene_chunks[idx] if idx < len(scene_chunks) else []
                if not chunk:
                    LOGGER.info(
                        "Skipping GPU %s: no scenes assigned",
                        str(gpu_idx),
                        extra={"stage": "trellis", "gpu": str(gpu_idx)},
                    )
                    continue
                proc = mp.Process(
                    target=_trellis_worker_entry,
                    args=(gpu_idx, chunk, args_dict, only_obj_ids, result_queue),
                )
                proc.start()
                processes.append((proc, gpu_idx))
                started += 1

            for proc, gpu_idx in processes:
                proc.join()
                if proc.exitcode not in (0, None):
                    LOGGER.error(
                        "Worker on GPU %s exited with code %s",
                        str(gpu_idx),
                        str(proc.exitcode),
                        extra={"stage": "trellis", "gpu": str(gpu_idx)},
                    )

            for _ in range(started):
                try:
                    payload = result_queue.get(timeout=2.0)
                except queue.Empty:
                    break
                overall.extend(payload.get("summary", []))
            result_queue.close()
            result_queue.join_thread()
        else:
            init_trellis_pipeline_once(model_id=args.model_id, device=args.device)
            overall = process_scene_batch(selected_scenes, args, only_obj_ids)

    LOGGER.info("stage_trellis finished: %s", json.dumps(overall), extra={"stage": "trellis"})


if __name__ == "__main__":
    main()
