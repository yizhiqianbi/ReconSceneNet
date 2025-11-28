from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import logging
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch

from pipeline_utils import get_logger

_LOGGER_NAME = "stage_inpaint_groundsam"
_DEFAULT_GROUNDED_SAM_ROOT = Path("/root/csz/code/Grounded-SAM-2")
_MASK_EXTENSIONS = (".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG", ".webp", ".WEBP")


@dataclass
class _RuntimeBundle:
    module: types.ModuleType
    predictor: object
    grounding_model: object
    args: types.SimpleNamespace
    key: Tuple[str, str, str, str, str, str]


_RUNTIME_CACHE: Dict[Tuple[str, str, str, str, str, str], _RuntimeBundle] = {}


@functools.lru_cache(maxsize=1)
def _load_generate_script() -> types.ModuleType:
    """Import the standalone Grounded-SAM helper used by ForTest scripts."""
    here = Path(__file__).resolve().parent
    script_path = here.parent.parent / "ForTest" / "script" / "test_inpaint" / "generate_occlusion_masks.py"
    if not script_path.is_file():
        raise FileNotFoundError(f"Grounded-SAM helper script missing: {script_path}")

    spec = importlib.util.spec_from_file_location("generate_occlusion_masks_stage", str(script_path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module  # allow recursive imports inside script
    spec.loader.exec_module(module)  # type: ignore[attr-defined]
    return module


def _prepare_runtime(
    grounded_sam_root: Path,
    sam2_config: Optional[str],
    sam2_checkpoint: Optional[Path],
    grounding_config: Optional[Path],
    grounding_checkpoint: Optional[Path],
    device: str,
    box_threshold: float,
    text_threshold: float,
    overwrite: bool,
    visualize: bool,
) -> _RuntimeBundle:
    """Build and memoize Grounded-SAM detectors for the current configuration."""
    module = _load_generate_script()
    root = grounded_sam_root.expanduser().resolve()
    cfg = types.SimpleNamespace(
        grounded_sam_root=root,
        sam2_config=sam2_config,
        sam2_checkpoint=(sam2_checkpoint.expanduser() if sam2_checkpoint else None),
        grounding_config=(grounding_config.expanduser() if grounding_config else None),
        grounding_checkpoint=(grounding_checkpoint.expanduser() if grounding_checkpoint else None),
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        device=device,
        overwrite=overwrite,
        visualize=visualize,
    )
    module.resolve_default_paths(cfg)
    sam2_cfg_str = str(cfg.sam2_config)
    sam2_ckpt_path = Path(cfg.sam2_checkpoint).expanduser().resolve()
    grounding_cfg_path = Path(cfg.grounding_config).expanduser().resolve()
    grounding_ckpt_path = Path(cfg.grounding_checkpoint).expanduser().resolve()
    cache_key = (
        str(root),
        sam2_cfg_str,
        str(sam2_ckpt_path),
        str(grounding_cfg_path),
        str(grounding_ckpt_path),
        device,
    )
    bundle = _RUNTIME_CACHE.get(cache_key)
    if bundle is None:
        predictor, grounding_model = module.build_models(cfg)
        args_obj = types.SimpleNamespace(
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=device,
            overwrite=overwrite,
            visualize=visualize,
        )
        bundle = _RuntimeBundle(
            module=module,
            predictor=predictor,
            grounding_model=grounding_model,
            args=args_obj,
            key=cache_key,
        )
        _RUNTIME_CACHE[cache_key] = bundle
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    else:
        bundle.args.box_threshold = box_threshold
        bundle.args.text_threshold = text_threshold
        bundle.args.overwrite = overwrite
        bundle.args.visualize = visualize
    return bundle


def _normalize_scene_id(value: str) -> str:
    text = str(value).strip()
    if not text:
        return ""
    if text.endswith(".json"):
        text = text[:-5]
    if text.startswith("scene_"):
        text = text[6:]
    return text.strip().strip(os.sep)


def _as_str_list(value: object) -> List[str]:
    if isinstance(value, list):
        return [str(v) for v in value if v is not None and str(v)]
    if value is None:
        return []
    text = str(value)
    return [text] if text else []


def _find_with_stem(directory: Path, stem: str) -> Optional[Path]:
    if not stem:
        return None
    for ext in _MASK_EXTENSIONS:
        candidate = directory / f"{stem}{ext}"
        if candidate.is_file():
            return candidate
    if directory.is_dir():
        matches = sorted(p for p in directory.glob(f"{stem}.*") if p.is_file())
        if matches:
            return matches[0]
    return None


def _resolve_scene_root(base: Path, scene_id: str) -> Optional[Path]:
    candidates = [
        base / "train_scenes" / scene_id,
        base / "scenes" / scene_id,
        base / scene_id,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _fallback_raw_dirs(source_root: Path, scene_id: str, obj_id: str) -> List[Path]:
    return [
        source_root / "train_scenes" / scene_id / obj_id / "raw_jpg",
        source_root / scene_id / obj_id / "raw_jpg",
    ]


def _rewrite_meta(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _process_scene(scene_id: str, runtime: _RuntimeBundle, opts: types.SimpleNamespace, logger: logging.Logger) -> Dict[str, int]:
    stats: Dict[str, int] = {
        "scene_id": scene_id,
        "items_total": 0,
        "items_filtered": 0,
        "items_skipped_no_prompts": 0,
        "items_missing_scene": 0,
        "items_missing_object": 0,
        "items_missing_masked": 0,
        "items_missing_raw": 0,
        "items_processed": 0,
        "items_generated": 0,
        "items_existing": 0,
        "masks_non_empty": 0,
        "masks_empty": 0,
        "errors": 0,
        "dry_run_items": 0,
    }

    index_path = opts.to_inpaint_root / "index" / f"scene_{scene_id}.json"
    if not index_path.is_file():
        logger.warning("Scene index missing for %s: %s", scene_id, index_path)
        return stats

    with open(index_path, "r", encoding="utf-8") as f:
        scene_blob = json.load(f)
    items = scene_blob.get("items") or []
    stats["items_total"] = len(items)

    scene_root = _resolve_scene_root(opts.to_inpaint_root, scene_id)
    if scene_root is None:
        stats["items_missing_scene"] = len(items)
        logger.warning("Scene directory not found for %s under %s", scene_id, opts.to_inpaint_root)
        return stats

    processed_count = 0
    for entry in items:
        obj_id = str(entry.get("obj_id") or "")
        timestamp = str(entry.get("timestamp") or "")
        if not obj_id or not timestamp:
            stats["items_filtered"] += 1
            continue

        model_output = entry.get("model_output") or {}
        if opts.only_needs and not bool(model_output.get("needs_completion")):
            stats["items_filtered"] += 1
            continue
        if opts.only_occlusion and model_output.get("type") != "occlusion":
            stats["items_filtered"] += 1
            continue

        occlusion_terms = _as_str_list(model_output.get("occlusion_by"))
        prompts, skipped_terms = runtime.module.normalize_prompts(occlusion_terms)
        if opts.skip_empty_prompts and not prompts:
            stats["items_skipped_no_prompts"] += 1
            continue

        obj_dir = scene_root / obj_id
        if not obj_dir.is_dir():
            stats["items_missing_object"] += 1
            logger.debug("Object directory missing: %s/%s", scene_id, obj_id)
            continue

        masked_dir = obj_dir / "masked_image" / opts.mask_source
        masked_path = _find_with_stem(masked_dir, timestamp)
        if masked_path is None:
            stats["items_missing_masked"] += 1

        raw_dir = obj_dir / "raw_jpg"
        raw_path = _find_with_stem(raw_dir, timestamp)
        if raw_path is None and opts.source_scenes_root is not None:
            for fallback_dir in _fallback_raw_dirs(opts.source_scenes_root, scene_id, obj_id):
                raw_path = _find_with_stem(fallback_dir, timestamp)
                if raw_path is not None:
                    break
        if raw_path is None:
            stats["items_missing_raw"] += 1
            logger.debug("Raw image missing for %s/%s/%s", scene_id, obj_id, timestamp)
            continue

        if opts.max_items is not None and processed_count >= opts.max_items:
            break
        processed_count += 1
        stats["items_processed"] += 1

        if opts.dry_run:
            stats["dry_run_items"] += 1
            logger.info(
                "Dry-run scene=%s obj=%s ts=%s prompts=%s",
                scene_id,
                obj_id,
                timestamp,
                ", ".join(prompts) if prompts else "-",
            )
            continue

        output_dir = obj_dir / opts.output_subdir
        mask_path = output_dir / f"{timestamp}_occlusion_mask.png"
        existed_before = mask_path.exists()

        runtime.args.box_threshold = opts.box_threshold
        runtime.args.text_threshold = opts.text_threshold
        runtime.args.overwrite = opts.overwrite
        runtime.args.visualize = opts.visualize

        payload = {
            "scene_id": scene_id,
            "obj_id": obj_id,
            "raw_image": str(raw_path),
            "vlm": model_output,
        }
        if masked_path is not None:
            payload["masked_image"] = str(masked_path)

        try:
            meta = runtime.module.process_item(
                item=payload,
                scene_root=scene_root,
                output_subdir=opts.output_subdir,
                sam2_predictor=runtime.predictor,
                grounding_model=runtime.grounding_model,
                args=runtime.args,
            )
        except Exception as exc:  # defensive logging
            stats["errors"] += 1
            logger.exception("Grounded-SAM failed for %s/%s/%s: %s", scene_id, obj_id, timestamp, exc)
            continue

        if existed_before and not opts.overwrite:
            stats["items_existing"] += 1
        else:
            stats["items_generated"] += 1

        mask_pixels = int(meta.get("mask_pixels") or 0)
        if mask_pixels > 0:
            stats["masks_non_empty"] += 1
        else:
            stats["masks_empty"] += 1

        meta_path = mask_path.with_name(mask_path.name.replace("_occlusion_mask.png", "_occlusion_meta.json"))
        meta.setdefault("prompts", prompts)
        meta.setdefault("skipped_terms", skipped_terms)
        meta.update(
            {
                "scene_id": scene_id,
                "obj_id": obj_id,
                "item_id": entry.get("item_id"),
                "timestamp": timestamp,
                "model_output": model_output,
                "mask_exists_pre_run": bool(existed_before),
            }
        )

        try:
            raw_rel = str(raw_path.relative_to(obj_dir))
        except ValueError:
            raw_rel = str(raw_path)
        meta["raw_image_rel"] = raw_rel

        if masked_path is not None:
            try:
                masked_rel = str(masked_path.relative_to(obj_dir))
            except ValueError:
                masked_rel = str(masked_path)
            meta.setdefault("masked_image", str(masked_path))
            meta["masked_image_rel"] = masked_rel

        try:
            mask_rel = str(mask_path.relative_to(obj_dir))
        except ValueError:
            mask_rel = str(mask_path)
        meta["mask_rel"] = mask_rel

        try:
            _rewrite_meta(meta_path, meta)
        except Exception as exc:
            stats["errors"] += 1
            logger.warning("Failed to write meta for %s/%s/%s: %s", scene_id, obj_id, timestamp, exc)

    logger.info(
        "Scene %s: processed=%d generated=%d existing=%d non_empty=%d missing_raw=%d errors=%d",
        scene_id,
        stats["items_processed"],
        stats["items_generated"],
        stats["items_existing"],
        stats["masks_non_empty"],
        stats["items_missing_raw"],
        stats["errors"],
    )
    return stats


def run_groundsam_for_scene(
    scene: str,
    to_inpaint_root: str,
    *,
    output_subdir: str = "occlusion_mask/grounded_sam2_union",
    mask_source: str = "sam_mask_sam2",
    grounded_sam_root: Optional[str] = None,
    sam2_config: Optional[str] = None,
    sam2_checkpoint: Optional[str] = None,
    grounding_config: Optional[str] = None,
    grounding_checkpoint: Optional[str] = None,
    device: str = "cuda",
    box_threshold: float = 0.30,
    text_threshold: float = 0.25,
    overwrite: bool = False,
    visualize: bool = False,
    max_items: Optional[int] = None,
    only_needs_completion: bool = False,
    only_occlusion: bool = False,
    skip_empty_prompts: bool = False,
    dry_run: bool = False,
    source_scenes_root: Optional[str] = None,
    log_level: str = "INFO",
) -> Dict[str, int]:
    """Public helper suitable for importing in pipeline workers."""
    logger = get_logger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))

    scene_path = Path(scene)
    if scene_path.exists():
        if scene_path.is_file():
            scene_id = _normalize_scene_id(scene_path.stem)
        else:
            scene_id = ""
            for part in reversed(scene_path.parts):
                normalized = _normalize_scene_id(part)
                if normalized:
                    scene_id = normalized
                    break
    else:
        scene_id = _normalize_scene_id(str(scene))

    if not scene_id:
        raise ValueError(f"Unable to infer scene id from input: {scene}")

    to_root = Path(to_inpaint_root).expanduser()
    output_subdir_path = Path(output_subdir)
    if output_subdir_path.is_absolute():
        raise ValueError("output_subdir must be a relative path inside each object directory.")

    grounded_root_path = Path(grounded_sam_root or _DEFAULT_GROUNDED_SAM_ROOT).expanduser()
    sam2_ckpt_path = Path(sam2_checkpoint).expanduser() if sam2_checkpoint else None
    grounding_cfg_path = Path(grounding_config).expanduser() if grounding_config else None
    grounding_ckpt_path = Path(grounding_checkpoint).expanduser() if grounding_checkpoint else None

    runtime = _prepare_runtime(
        grounded_root_path,
        sam2_config,
        sam2_ckpt_path,
        grounding_cfg_path,
        grounding_ckpt_path,
        device,
        box_threshold,
        text_threshold,
        overwrite,
        visualize,
    )

    source_root = Path(source_scenes_root).expanduser() if source_scenes_root else None
    options = types.SimpleNamespace(
        to_inpaint_root=to_root,
        mask_source=mask_source,
        output_subdir=output_subdir_path,
        max_items=max_items,
        only_needs=only_needs_completion,
        only_occlusion=only_occlusion,
        skip_empty_prompts=skip_empty_prompts,
        overwrite=overwrite,
        visualize=visualize,
        dry_run=dry_run,
        source_scenes_root=source_root,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
    )

    return _process_scene(scene_id, runtime, options, logger)


def _collect_scene_ids(args: argparse.Namespace, index_dir: Path) -> List[str]:
    scene_ids: List[str] = []

    if args.scene_id:
        for token in args.scene_id:
            for part in str(token).split(","):
                normalized = _normalize_scene_id(part)
                if normalized:
                    scene_ids.append(normalized)

    if args.scene_list:
        list_path = Path(args.scene_list).expanduser()
        if not list_path.is_file():
            raise FileNotFoundError(f"Scene list file missing: {list_path}")
        with open(list_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                normalized = _normalize_scene_id(line)
                if normalized:
                    scene_ids.append(normalized)

    if not scene_ids:
        if not index_dir.is_dir():
            raise FileNotFoundError(f"Index directory not found: {index_dir}")
        for json_path in sorted(index_dir.glob("scene_*.json")):
            normalized = _normalize_scene_id(json_path.stem)
            if normalized:
                scene_ids.append(normalized)

    ordered: List[str] = []
    seen: set[str] = set()
    for sid in scene_ids:
        if sid not in seen:
            seen.add(sid)
            ordered.append(sid)
    return ordered


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate occlusion masks for inpaint candidates via Grounded-SAM.")
    parser.add_argument("--to-inpaint-root", required=True, help="Root produced by stage_to_inpaint (contains index/).")
    parser.add_argument("--scene-id", action="append", help="Scene id or path (repeatable or comma separated).")
    parser.add_argument("--scene-list", help="Text file containing scene ids to process.")
    parser.add_argument("--mask-source", default="sam_mask_sam2", help="Name of subdir under masked_image for source masks.")
    parser.add_argument("--output-subdir", default="occlusion_mask/grounded_sam2_union", help="Relative output subdir inside each object.")
    parser.add_argument("--grounded-sam-root", default=str(_DEFAULT_GROUNDED_SAM_ROOT), help="Grounded-SAM-2 repository path.")
    parser.add_argument("--sam2-config", help="SAM2 config file (Hydra path).")
    parser.add_argument("--sam2-checkpoint", help="SAM2 checkpoint path.")
    parser.add_argument("--grounding-config", help="GroundingDINO config path.")
    parser.add_argument("--grounding-checkpoint", help="GroundingDINO checkpoint path.")
    parser.add_argument("--box-threshold", type=float, default=0.30, help="GroundingDINO box threshold.")
    parser.add_argument("--text-threshold", type=float, default=0.25, help="GroundingDINO text threshold.")
    parser.add_argument("--device", default="cuda", help="Computation device for SAM2 and GroundingDINO.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate masks even if they already exist.")
    parser.add_argument("--visualize", action="store_true", help="Request overlay visualizations (handled in helper).")
    parser.add_argument("--max-items", type=int, help="Maximum items per scene to process.")
    parser.add_argument("--max-scenes", type=int, help="Limit number of scenes to run.")
    parser.add_argument("--only-needs", action="store_true", help="Only process items flagged needs_completion=true.")
    parser.add_argument("--only-occlusion", action="store_true", help="Only process items classified as occlusion.")
    parser.add_argument("--skip-empty-prompts", action="store_true", help="Skip when occlusion prompts map to nothing.")
    parser.add_argument("--dry-run", action="store_true", help="Log planned work without running Grounded-SAM.")
    parser.add_argument("--source-scenes-root", help="Optional fallback root for raw_jpg lookup.")
    parser.add_argument("--log-level", default="INFO", help="Logging level.")
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = get_logger(_LOGGER_NAME)
    logger.setLevel(getattr(logging, args.log_level.upper(), logging.INFO))

    to_root = Path(args.to_inpaint_root).expanduser()
    index_dir = to_root / "index"

    try:
        scene_ids = _collect_scene_ids(args, index_dir)
    except Exception as exc:
        logger.error("Failed to collect scenes: %s", exc)
        return 1

    if args.max_scenes is not None:
        scene_ids = scene_ids[: args.max_scenes]

    if not scene_ids:
        logger.warning("No scenes to process.")
        return 0

    summary: Dict[str, int] = {"scenes": 0}
    for scene_id in scene_ids:
        try:
            stats = run_groundsam_for_scene(
                scene_id,
                args.to_inpaint_root,
                output_subdir=args.output_subdir,
                mask_source=args.mask_source,
                grounded_sam_root=args.grounded_sam_root,
                sam2_config=args.sam2_config,
                sam2_checkpoint=args.sam2_checkpoint,
                grounding_config=args.grounding_config,
                grounding_checkpoint=args.grounding_checkpoint,
                device=args.device,
                box_threshold=args.box_threshold,
                text_threshold=args.text_threshold,
                overwrite=args.overwrite,
                visualize=args.visualize,
                max_items=args.max_items,
                only_needs_completion=args.only_needs,
                only_occlusion=args.only_occlusion,
                skip_empty_prompts=args.skip_empty_prompts,
                dry_run=args.dry_run,
                source_scenes_root=args.source_scenes_root,
                log_level=args.log_level,
            )
        except Exception as exc:
            logger.exception("Processing scene %s failed: %s", scene_id, exc)
            continue

        summary["scenes"] += 1
        for key, value in stats.items():
            if key == "scene_id":
                continue
            summary[key] = summary.get(key, 0) + int(value)

    logger.info(
        "Run summary: scenes=%d items=%d generated=%d existing=%d non_empty=%d empty=%d missing_raw=%d errors=%d",
        summary.get("scenes", 0),
        summary.get("items_processed", 0),
        summary.get("items_generated", 0),
        summary.get("items_existing", 0),
        summary.get("masks_non_empty", 0),
        summary.get("masks_empty", 0),
        summary.get("items_missing_raw", 0),
        summary.get("errors", 0),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
