import os
import json
from typing import Dict, Any, List, Optional

import numpy as np
import cv2
import torch

from pipeline_utils import ensure_dir
from pipeline_utils import get_logger


def _sorted_frames(video_dir: str) -> List[str]:
    fs = [f for f in os.listdir(video_dir) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    fs.sort()
    return fs


def _solidify_mask(mask_bool: np.ndarray,
                   close_kernel_size: int = 7,
                   close_iterations: int = 1,
                   fill_holes: bool = True) -> np.ndarray:
    if mask_bool.dtype != np.bool_:
        mask_bool = mask_bool.astype(bool)
    k = int(max(1, close_kernel_size))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = (mask_bool.astype(np.uint8) * 255)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel, iterations=int(max(1, close_iterations)))

    if fill_holes:
        h, w = m.shape[:2]
        flood = m.copy()
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(flood, ff_mask, (0, 0), 255)
        holes = cv2.bitwise_not(flood)
        m = cv2.bitwise_or(m, holes)
    return (m > 127)


def _pick_start_timestamp(obj_dir: str) -> Optional[str]:
    scene_dir = os.path.dirname(obj_dir)
    cand = [
        os.path.join(scene_dir, "ca1m_filter.json"),
    ]
    if "by_obj_id/scenes" in cand[0]:
        cand.append(cand[0].replace("by_obj_id/scenes", "scenes"))
    if "by_obj_id/train_scenes" in cand[0]:
        cand.append(cand[0].replace("by_obj_id/train_scenes", "train_scenes"))
    if "by_obj_id/test_scenes2" in cand[0]:
        cand.append(cand[0].replace("by_obj_id/test_scenes2", "train_scenes2"))

    try:
        path = None
        for p in cand:
            if os.path.exists(p):
                path = p
                break
        if path is None:
            return None
        with open(path, "r") as f:
            flt = json.load(f)
        mob = flt.get("matched_objects_by_id") or {}
        obj_id = os.path.basename(obj_dir.rstrip('/'))
        cand_list = mob.get(obj_id)
        if not isinstance(cand_list, list) or len(cand_list) == 0:
            return None

        def _score(e: Dict[str, Any]) -> float:
            iou = float(e.get("iou", -1.0) or -1.0)
            if iou >= 0:
                return iou
            return float(e.get("prediction_score", 0.0) or 0.0)

        best = max(cand_list, key=_score)
        ts = str(best.get("timestamp"))
        return ts
    except Exception:
        return None


def _load_info_list(obj_dir: str) -> List[Dict[str, Any]]:
    info_path = os.path.join(obj_dir, "info.json")
    with open(info_path, "r") as f:
        return json.load(f)


def _box_from_info_at_timestamp(info_list: List[Dict[str, Any]], ts: Optional[str]) -> np.ndarray:
    rec = None
    if ts is not None:
        for r in info_list:
            try:
                if str(r.get("timestamp")) == str(ts):
                    rec = r
                    break
            except Exception:
                pass
    if rec is None:
        rec = info_list[0] if len(info_list) else {"box_2d_rend": [0, 0, 1, 1]}
    b = np.array(rec.get("box_2d_rend", [0, 0, 1, 1]), dtype=np.float32)
    return b


def run_sam2_for_scene(scene_dir: str,
                       out_dir_name: str = "sam_mask",
                       device: str = "cuda",
                       model_cfg: str = "configs/sam2.1/sam2.1_hiera_l.yaml",
                       ckpt_path: str = "/root/csz/code/sam2/checkpoints/sam2.1_hiera_large.pt",
                       logit_threshold: float = -0.2,
                       roi_penalty: float = 4.0) -> bool:
    logger = get_logger("stage_sam2")
    scene_name = os.path.basename(scene_dir.rstrip('/'))
    logger.info("start scene=%s", scene_name, extra={"stage": "sam2", "scene": scene_name})
    if not os.path.isdir(scene_dir):
        logger.warning("skip non-directory scene: %s", scene_dir, extra={"stage": "sam2", "scene": scene_name})
        return False

    try:
        obj_ids = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
        obj_ids.sort()
    except Exception as e:
        logger.error("list objects failed scene=%s err=%s", scene_dir, str(e), extra={"stage": "sam2", "scene": scene_name})
        return False

    # Build predictors once per scene
    try:
        from sam2.build_sam import build_sam2, build_sam2_video_predictor  # type: ignore
        from sam2.sam2_image_predictor import SAM2ImagePredictor  # type: ignore
        sam_model = build_sam2(model_cfg, ckpt_path, device=device)
        image_predictor = SAM2ImagePredictor(sam_model)
        video_predictor = build_sam2_video_predictor(model_cfg, ckpt_path, device=device)
    except Exception as e:
        logger.error("sam2 init failed: %s", str(e), extra={"stage": "sam2"})
        return False

    success_any = False
    for obj_id in obj_ids:
        obj_dir = os.path.join(scene_dir, obj_id)
        try:
            ok = _run_sam2_for_object(
                obj_dir=obj_dir,
                out_dir_name=out_dir_name,
                device=device,
                image_predictor=image_predictor,
                video_predictor=video_predictor,
                logit_threshold=logit_threshold,
                roi_penalty=roi_penalty,
            )
            success_any = success_any or bool(ok)
        except Exception as e:
            logger.warning("object failed: %s err=%s", obj_dir, str(e), extra={"stage": "sam2", "scene": scene_name, "obj": obj_id})
    logger.info("scene done=%s any_success=%s", scene_name, str(success_any), extra={"stage": "sam2", "scene": scene_name})
    return success_any


def _run_sam2_for_object(obj_dir: str,
                         out_dir_name: str,
                         device: str,
                         image_predictor,
                         video_predictor,
                         logit_threshold: float,
                         roi_penalty: float) -> bool:
    logger = get_logger("stage_sam2")
    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        logger.warning("skip, missing info.json", extra={"obj": os.path.basename(obj_dir), "stage": "sam2"})
        return False

    info_list = _load_info_list(obj_dir)
    rgb_dir = os.path.join(obj_dir, "raw_jpg")
    if not os.path.isdir(rgb_dir):
        rgb_dir = os.path.join(obj_dir, "wide")
    frames = _sorted_frames(rgb_dir)
    if len(frames) == 0:
        logger.warning("skip, no frames in %s", rgb_dir, extra={"obj": os.path.basename(obj_dir), "stage": "sam2"})
        return False

    start_ts = _pick_start_timestamp(obj_dir)
    frame_stems: List[str] = [os.path.splitext(f)[0] for f in frames]
    if start_ts is None or start_ts not in frame_stems:
        init_idx = 0
        start_ts = frame_stems[0]
    else:
        init_idx = frame_stems.index(start_ts)

    # Build initial mask using image predictor and bbox
    init_frame_path = os.path.join(rgb_dir, frames[init_idx])
    img0 = cv2.imread(init_frame_path, cv2.IMREAD_COLOR)
    if img0 is None:
        return False
    img_rgb = cv2.cvtColor(img0, cv2.COLOR_BGR2RGB)
    image_predictor.set_image(img_rgb)

    box = _box_from_info_at_timestamp(info_list, start_ts)
    # image predictor expects (N,4)
    import torch as _torch
    masks, scores, logits = image_predictor.predict(
        point_coords=None,
        point_labels=None,
        box=_torch.from_numpy(box[None, :]).to(device),
        multimask_output=False,
    )
    if masks.ndim == 4:
        masks = masks.squeeze(1)
    init_mask = (masks[0] > 0)
    # light solidify and slight dilation
    try:
        init_mask = _solidify_mask(init_mask)
        _k = 3
        if _k % 2 == 0:
            _k += 1
        _ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (_k, _k))
        init_mask = cv2.dilate((init_mask.astype(np.uint8) * 255), _ker, iterations=1) > 127
    except Exception:
        pass

    # Init video state and add mask
    state = video_predictor.init_state(video_path=rgb_dir)
    video_predictor.reset_state(state)
    _ = video_predictor.add_new_mask(
        inference_state=state,
        frame_idx=int(init_idx),
        obj_id=0,
        mask=init_mask,
    )

    # propagate
    video_segments: Dict[int, Dict[int, np.ndarray]] = {}
    for out_fidx, out_oids, out_logits in video_predictor.propagate_in_video(state):
        # ROI from prior mask if available (light constraint)
        H = out_logits[0].shape[-2]
        W = out_logits[0].shape[-1]
        roi = None
        prior_dir = os.path.join(obj_dir, "mask")
        if os.path.isdir(prior_dir):
            f = frames[out_fidx]
            stem = os.path.splitext(f)[0]
            mp = os.path.join(prior_dir, f"{stem}.png")
            mm = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            if mm is not None:
                try:
                    img_path = os.path.join(rgb_dir, f)
                    img0 = cv2.imread(img_path, cv2.IMREAD_COLOR)
                    if img0 is not None:
                        ih, iw = img0.shape[:2]
                        if (mm.shape[0] != ih) or (mm.shape[1] != iw):
                            mm = cv2.resize(mm, (iw, ih), interpolation=cv2.INTER_NEAREST)
                except Exception:
                    pass
                if (mm.shape[0] != H) or (mm.shape[1] != W):
                    mm = cv2.resize(mm, (W, H), interpolation=cv2.INTER_NEAREST)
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
            lg = out_logits[k]
            if lg.ndim == 3:
                lg = lg.squeeze(0)
            # apply light ROI penalty
            lg = lg.clone()
            import torch as _torch
            roi_t = _torch.from_numpy(roi).to(lg.device, dtype=_torch.bool)
            lg[~roi_t] -= float(roi_penalty)
            mask = (lg > float(logit_threshold)).detach().cpu().numpy().astype(bool)
            mask = _solidify_mask(mask)
            video_segments.setdefault(out_fidx, {})[0] = mask

    out_dir = os.path.join(obj_dir, out_dir_name)
    ensure_dir(out_dir)
    mask_source_name = out_dir_name.strip("/").split("/")[-1] if out_dir_name else "sam_mask_sam2"
    masked_out_dir = os.path.join(obj_dir, "masked_image", mask_source_name)
    ensure_dir(masked_out_dir)
    for fidx, d in video_segments.items():
        if 0 not in d:
            continue
        fname = os.path.splitext(frames[fidx])[0] + ".png"
        mask_bool = d[0].astype(bool)
        mask_u8 = (mask_bool.astype(np.uint8) * 255)
        cv2.imwrite(os.path.join(out_dir, fname), mask_u8)

        raw_path = os.path.join(rgb_dir, frames[fidx])
        raw_img = cv2.imread(raw_path, cv2.IMREAD_COLOR)
        if raw_img is None:
            continue
        rh, rw = raw_img.shape[:2]
        mh, mw = mask_bool.shape
        if (mh, mw) != (rh, rw):
            resized_mask = cv2.resize(mask_u8, (rw, rh), interpolation=cv2.INTER_NEAREST)
        else:
            resized_mask = mask_u8
        masked_img = raw_img.copy()
        masked_img[resized_mask == 0] = 0
        cv2.imwrite(os.path.join(masked_out_dir, fname), masked_img)

    logger.info("done out_dir=%s", out_dir, extra={"obj": os.path.basename(obj_dir), "stage": "sam2"})
    return True


def run_sam2_for_scenes_sharded(scenes_dir: str,
                                host_index: int,
                                total_hosts: int,
                                out_dir_name: str = "sam_mask",
                                device: str = "cuda") -> bool:
    logger = get_logger("stage_sam2")
    try:
        all_scenes = [d for d in os.listdir(scenes_dir) if os.path.isdir(os.path.join(scenes_dir, d))]
        all_scenes.sort()
    except Exception as e:
        logger.error("list scenes failed: %s", str(e), extra={"stage": "sam2"})
        return False
    shard = all_scenes[host_index::total_hosts] if total_hosts and total_hosts > 1 else all_scenes
    success_any = False
    for scene in shard:
        ok = run_sam2_for_scene(os.path.join(scenes_dir, scene), out_dir_name=out_dir_name, device=device)
        success_any = success_any or bool(ok)
    return success_any
