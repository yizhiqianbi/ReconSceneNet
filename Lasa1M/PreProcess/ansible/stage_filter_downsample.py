import os
from typing import Optional, Dict, Any, List
import json
import time

from pipeline_utils import get_logger


def _load_module():
    import importlib.util, sys
    here = os.path.dirname(__file__)
    script_path = os.path.abspath(os.path.join(here, "..", "..", "ForTest", "script", "filter_and_downsample.py"))
    spec = importlib.util.spec_from_file_location("filter_and_downsample", script_path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    assert spec and spec.loader
    sys.modules[spec.name] = mod  # ensure decorators (dataclass) can resolve module in sys.modules
    spec.loader.exec_module(mod)  # type: ignore[assignment]
    return mod


def run_filter_ds_for_scene(
    scene_dir: str,
    min_pixels: int = 1000,
    max_fill_ratio: float = 0.60,
    min_views: int = 3,
    max_views: int = 15,
    batch_size: int = 8,
    doubao_model: str = "doubao-seed-1-6-vision-250815",
    doubao_base_url: Optional[str] = None,
    doubao_api_key: Optional[str] = None,
    dry_run: bool = False,
    masked_src_rel: Optional[str] = None,
    eval_only: bool = False,
) -> bool:
    logger = get_logger("stage_fds")
    mod = _load_module()

    cfg = mod.FilterConfig(
        min_pixels=int(min_pixels),
        max_fill_ratio=float(max_fill_ratio),
        min_views=int(min_views),
        max_views=int(max_views),
        batch_size=int(batch_size),
        dry_run=bool(dry_run),
    )

    db_cfg = mod.DoubaoConfig(
        model=str(doubao_model),
        base_url=(doubao_base_url or os.getenv("DOUBAO_BASE_URL", "https://ark.cn-beijing.volces.com/api/v3")),
        api_key=(doubao_api_key if doubao_api_key is not None else mod._pick_api_key_from_env()),
    )
    try:
        evaluator = mod.DoubaoViewEvaluator(db_cfg)
    except Exception:
        evaluator = None
    if evaluator and not evaluator.is_available():
        evaluator = None

    def _eval_object_custom(obj_dir: str) -> dict:
        masked_dir = os.path.join(obj_dir, *(masked_src_rel.split('/') if masked_src_rel else ("vlm_eval_sam2", "masked_image")))
        raw_dir = os.path.join(obj_dir, "raw_jpg")
        images = mod._list_image_files(masked_dir, mod.MASK_EXTS)
        views = []
        for name in images:
            stem, _ = os.path.splitext(name)
            raw_path = mod._find_raw_image(raw_dir, stem) or os.path.join(masked_dir, name)
            views.append({"stem": stem, "masked_path": os.path.join(masked_dir, name), "raw_path": raw_path})
        result: Dict[str, Any] = {"object_dir": obj_dir, "status": "skipped", "filter": {}}
        if not views:
            return result
        evaluation = (
            evaluator.evaluate_object(os.path.basename(obj_dir), views, int(batch_size))
            if (evaluator and evaluator.is_available())
            else {"status": "skipped", "reason": "no_evaluator"}
        )
        result["status"] = "processed"
        result["evaluation"] = evaluation
        # write summary next to masked_image parent
        out_dir = os.path.dirname(masked_dir)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "filter_eval_summary.json")
        if not dry_run:
            import json, time
            payload = {
                "object_id": os.path.basename(obj_dir),
                "timestamp": int(time.time()),
                "filter": {"final_kept": [v["stem"] for v in views]},
                "evaluation": evaluation,
                "masked_src_rel": masked_src_rel or "vlm_eval_sam2/masked_image",
            }
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        return result

    # 判定：数字目录=场景；否则视为对象
    scene_name = os.path.basename(scene_dir.rstrip('/'))
    is_scene = scene_name.isdigit()

    ok_any = False
    per_object: List[Dict[str, Any]] = []
    processed = removed = errors = 0

    if not is_scene:
        # 处理单个对象目录
        oid = scene_name
        res = _eval_object_custom(scene_dir) if (eval_only or masked_src_rel) else mod.process_object(scene_dir, cfg, evaluator)
        status = str(res.get("status"))
        if status == "processed":
            processed += 1
            ok_any = True
        elif status == "removed":
            removed += 1
            ok_any = True
        elif status == "error":
            errors += 1
        per_object.append({"object": oid, "status": status})
    else:
        # 处理场景目录（包含多个对象子目录）
        obj_ids = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
        obj_ids.sort()
        for oid in obj_ids:
            obj_dir = os.path.join(scene_dir, oid)
            res = _eval_object_custom(obj_dir) if (eval_only or masked_src_rel) else mod.process_object(obj_dir, cfg, evaluator)
            status = str(res.get("status"))
            if status == "processed":
                processed += 1
                ok_any = True
            elif status == "removed":
                removed += 1
                ok_any = True
            elif status == "error":
                errors += 1
            per_object.append({"object": oid, "status": status})

    # 写 scene 级别记录
    try:
        if not dry_run:
            # 场景 JSON 写入规则：
            # - 若 scene_dir 是场景目录（数字），写到该目录
            # - 若 scene_dir 是对象目录（非数字），且父目录是数字，则写到父目录
            write_dir = scene_dir
            scene_label = scene_name
            if not is_scene:
                parent = os.path.dirname(scene_dir.rstrip('/'))
                parent_name = os.path.basename(parent)
                if parent_name.isdigit():
                    write_dir = parent
                    scene_label = parent_name
                else:
                    write_dir = None  # 无法确定场景，跳过场景级 JSON

            payload = {
                "scene": scene_label,
                "timestamp": int(time.time()),
                "objects_total": len(per_object),
                "objects_processed": processed,
                "objects_removed": removed,
                "objects_error": errors,
                "objects": per_object,
            }
            if write_dir is not None:
                out_path = os.path.join(write_dir, "filter_ds_scene.json")
                with open(out_path, "w", encoding="utf-8") as f:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
    except Exception:
        pass

    logger.info("done scene=%s", os.path.basename(scene_dir), extra={"stage": "filter_ds", "scene": os.path.basename(scene_dir)})
    return ok_any
