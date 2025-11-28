
# hubin@x86_64-conda-linux-gnu ~
#  % python /root/autodl-tmp/hubin/ml-cubifyanything/data/scripts/RoboReferCA-1M-Process.py \
#   --val-root /root/autodl-tmp/hubin/ml-cubifyanything/data/val_test/42446540 \
#   --out /root/autodl-tmp/hubin/ml-cubifyanything/data/val_test/42446540_result.json \
#   --ram-ckpt /root/autodl-tmp/hubin/recognize-anything/pretrained/ram_plus_swin_large_14m.pth \
#   --gdino-cfg /root/autodl-tmp/hubin/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py \
#   --gdino-weights /root/autodl-tmp/hubin/GroundingDINO/weights/groundingdino_swint_ogc.pth \
#   --sample-ratio 5 \
#   --max-per-image 5 \
#   --gdino-box-thr 0.35 \
#   --gdino-text-thr 0.25 \
#   --iou-thr 0.6 \              --log-every 20 \       --debug-samples 5 \                                                                             
#   --vis-dir /root/autodl-tmp/hubin/ml-cubifyanything/data/val_test/vis
"""
RoboReferCA-1M 简化处理流程（VAL/val_test 模式）

流程：
1) 下采样选帧  →  2) RAM++ 取标签 + GroundingDINO 文本检测  →  3) IoU 多对一配对（保留每个 Predicted 的最大 IoU） → 4) 导出 matched_obj_ids

用法：
    python RoboReferCA-1M-Process.py \
        --val-root /path/to/val_or_val_test_scene_root_or_parent \
        --out results.json
"""

import os
import json
import random
from typing import List, Tuple, Dict, Any

import numpy as np
from PIL import Image

import torch

# 兼容性补丁：为旧版依赖提供 transformers.apply_chunking_to_forward
try:
    import transformers  # type: ignore
    try:
        import transformers.modeling_utils as _hf_mu  # type: ignore
        # 仅当缺失时，从 pytorch_utils 注入
        if not hasattr(_hf_mu, "apply_chunking_to_forward"):
            try:
                from transformers.pytorch_utils import apply_chunking_to_forward as _acf  # type: ignore
                setattr(_hf_mu, "apply_chunking_to_forward", _acf)
            except Exception:
                pass
    except Exception:
        pass
except Exception:
    pass

# RAM++ imports
from ram.models import ram_plus
from ram import get_transform, inference_ram as ram_inference
import sys
# /root/csz/code/GroundingDINO
sys.path.append("/root/csz/code/GroundingDINO")

# GroundingDINO imports
import cv2
from groundingdino.util.inference import (
    load_model as gdino_load_model,
    load_image as gdino_load_image,
    predict as gdino_predict,
)


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility across all libraries."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_iou_xyxy(box_a: List[float], box_b: List[float]) -> float:
    """
    Compute Intersection over Union (IoU) between two bounding boxes in xyxy format.
    
    Args:
        box_a: [x1, y1, x2, y2] format bounding box
        box_b: [x1, y1, x2, y2] format bounding box
    
    Returns:
        IoU score between 0.0 and 1.0
    """
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)
    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    area_a = max(0.0, (xa2 - xa1)) * max(0.0, (ya2 - ya1))
    area_b = max(0.0, (xb2 - xb1)) * max(0.0, (yb2 - yb1))
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


def nms_keep_best_per_pred(ca_boxes: List[List[float]], pred_boxes: List[List[float]], iou_threshold: float = 0.0) -> Dict[int, Dict[str, Any]]:
    """
    Multi-to-One Matching: Match multiple GT/CA-1M 2D bboxes to Model Predicted bboxes.
    
    Strategy: For each Model Predicted box (index j), find the CA-1M box with highest IoU.
    Keep the pairing only if IoU > iou_threshold, discard others.
    
    Args:
        ca_boxes: List of ground truth boxes in xyxy format
        pred_boxes: List of predicted boxes in xyxy format  
        iou_threshold: Minimum IoU threshold for valid matches
    
    Returns:
        Dictionary mapping pred_idx to match info:
        {pred_idx: {"best_match_ca_idx": i, "iou": iou, "ca_box": [...], "pred_box": [...]}}
    """
    result: Dict[int, Dict[str, Any]] = {}
    for j, pred in enumerate(pred_boxes):
        best_iou = -1.0
        best_i = -1
        for i, ca in enumerate(ca_boxes):
            iou = compute_iou_xyxy(ca, pred)
            if iou > best_iou:
                best_iou = iou
                best_i = i
        if best_i >= 0 and best_iou > iou_threshold:
            result[j] = {
                "best_match_ca_idx": best_i,
                "iou": float(best_iou),
                "ca_box": [float(x) for x in ca_boxes[best_i]],
                "pred_box": [float(x) for x in pred],
            }
    return result


class RAMPlusWrapper:
    """
    Wrapper for RAM++ (Recognize Anything Model Plus) for image tagging.
    
    RAM++ generates semantic tags from images without requiring manual labels,
    which are then used as text prompts for GroundingDINO detection.
    """
    
    def __init__(self, checkpoint: str, image_size: int = 384, device: str = None):
        """
        Initialize RAM++ model.
        
        Args:
            checkpoint: Path to RAM++ model checkpoint
            image_size: Input image size for the model
            device: Device to run inference on (auto-detect if None)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.transform = get_transform(image_size=image_size)
        self.model = ram_plus(pretrained=checkpoint, image_size=image_size, vit="swin_l").to(self.device).eval()

    @torch.no_grad()
    def infer_tags(self, image_path: str) -> Tuple[List[str], List[str]]:
        """
        Extract semantic tags from an image.
        
        Args:
            image_path: Path to input image
            
        Returns:
            Tuple of (english_tags, chinese_tags) as lists of strings
        """
        image = self.transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(self.device)
        tags_en, tags_zh = ram_inference(image, self.model)
        # tags_en/tags_zh are comma-separated strings; convert to lists and strip whitespace
        def split_tags(s):
            if isinstance(s, str):
                return [t.strip() for t in s.split(",") if t.strip()]
            return list(s)
        return split_tags(tags_en), split_tags(tags_zh)


class GroundingDINOWrapper:
    """
    Wrapper for GroundingDINO model for text-guided object detection.
    
    GroundingDINO takes text prompts (from RAM++ tags) and detects corresponding
    objects in images with bounding boxes and confidence scores.
    """
    
    def __init__(self, config_path: str, weights_path: str, device: str = None):
        """
        Initialize GroundingDINO model.
        
        Args:
            config_path: Path to model configuration file
            weights_path: Path to model weights
            device: Device to run inference on (auto-detect if None)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = gdino_load_model(config_path, weights_path, device=self.device)

    @torch.no_grad()
    def detect_with_text(self, image_path: str, classes: List[str], box_threshold: float = 0.35, text_threshold: float = 0.25) -> Tuple[List[List[float]], List[float], List[str]]:
        """
        Detect objects in image using text prompts.
        
        Args:
            image_path: Path to input image
            classes: List of class names/tags to detect
            box_threshold: Confidence threshold for bounding boxes
            text_threshold: Confidence threshold for text matching
            
        Returns:
            Tuple of (boxes_xyxy, scores, phrases)
            - boxes_xyxy: List of bounding boxes in [x1,y1,x2,y2] format
            - scores: List of confidence scores
            - phrases: List of detected phrase labels
        """
        # Load image (returns original numpy array and augmented tensor)
        image_source, image_tensor = gdino_load_image(image_path)
        # Assemble caption: recommend using ". " separator, util implementation auto-adds periods
        caption = ". ".join(classes)
        boxes_cxcywh, logits, phrases = gdino_predict(
            model=self.model,
            image=image_tensor,
            caption=caption,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            device=self.device,
        )
        # Convert center format to xyxy and map to original image size
        h, w, _ = image_source.shape
        boxes_abs = []
        for (cx, cy, bw, bh) in boxes_cxcywh.numpy().tolist():
            x1 = (cx - bw / 2.0) * w
            y1 = (cy - bh / 2.0) * h
            x2 = (cx + bw / 2.0) * w
            y2 = (cy + bh / 2.0) * h
            boxes_abs.append([x1, y1, x2, y2])
        scores = logits.numpy().tolist()
        return boxes_abs, scores, phrases


# COCO 读取逻辑已移除


def xywh_to_xyxy(box_xywh: List[float]) -> List[float]:
    """Convert bounding box from xywh to xyxy format."""
    x, y, w, h = box_xywh
    return [x, y, x + w, y + h]


# ---------------------- utils for logging & visualization ----------------------

def _ensure_dir(path: str) -> str:
    if path:
        os.makedirs(path, exist_ok=True)
    return path


def _draw_vis(image_path: str,
              gt_boxes: List[List[float]],
              pred_boxes: List[List[float]],
              match_dict: Dict[int, Dict[str, Any]],
              out_path: str) -> None:
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        return
    # draw GT in green
    for x1, y1, x2, y2 in gt_boxes:
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    # draw Pred in red and IoU text
    font = cv2.FONT_HERSHEY_SIMPLEX
    for j, (x1, y1, x2, y2) in enumerate(pred_boxes):
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
        info = match_dict.get(j)
        if info is not None:
            txt = f"IoU={info.get('iou', 0):.2f}"
            cv2.putText(img, txt, (int(x1), int(max(0, y1 - 5))), font, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, img)


# ---------------------- val/val_test Structure Support ----------------------

def _list_scene_roots(val_root: str) -> List[str]:
    """
    List all scene root directories (containing *.wide subdirectories).
    
    Args:
        val_root: Root directory to search
        
    Returns:
        List of scene root directory paths
    """
    if not os.path.isdir(val_root):
        return []
    names = os.listdir(val_root)
    # If current level contains *.wide directories, val_root itself is a scene root
    if any(name.endswith(".wide") for name in names):
        return [val_root]
    # Otherwise, take subdirectories as scene roots
    return [os.path.join(val_root, d) for d in names if os.path.isdir(os.path.join(val_root, d))]


def _collect_timestamps(scene_root: str) -> List[int]:
    """
    Collect timestamps from scene root directory.
    
    Extracts numeric prefixes from directory/file names as timestamps.
    
    Args:
        scene_root: Scene root directory path
        
    Returns:
        Sorted list of unique timestamps
    """
    timestamps = []
    for name in os.listdir(scene_root):
        base = name.split(".")[0]
        if base.isdigit():
            try:
                timestamps.append(int(base))
            except Exception:
                pass
    timestamps = sorted(list(set(timestamps)))
    return timestamps


def _load_instances_boxes_ids_cats(instances_path: str) -> Tuple[List[List[float]], List[str], List[str]]:
    """
    从 instances.json 读取 bbox 与对象ID。
    返回 (boxes_xyxy, obj_ids)，两者一一对应。
    """
    try:
        with open(instances_path, "r", encoding="utf-8") as f:
            instances = json.load(f)
    except Exception:
        return [], [], []
    boxes: List[List[float]] = []
    obj_ids: List[str] = []
    categories: List[str] = []
    if not isinstance(instances, list):
        return boxes, obj_ids, categories
    for inst in instances:
        box = inst.get("box_2d_proj") or inst.get("box_2d_rend")
        if isinstance(box, (list, tuple)) and len(box) == 4:
            x1, y1, x2, y2 = [float(v) for v in box]
            boxes.append([x1, y1, x2, y2])
            obj_ids.append(str(inst.get("id")))
            categories.append(str(inst.get("category") or ""))
    return boxes, obj_ids, categories


def _clamp_boxes_xyxy(boxes: List[List[float]], width: int, height: int) -> List[List[float]]:
    """
    Clamp bounding boxes to image boundaries and ensure valid format.
    
    Args:
        boxes: List of bounding boxes in xyxy format
        width: Image width
        height: Image height
        
    Returns:
        List of clamped and validated bounding boxes
    """
    clamped = []
    for x1, y1, x2, y2 in boxes:
        nx1 = max(0.0, min(float(width - 1), x1))
        ny1 = max(0.0, min(float(height - 1), y1))
        nx2 = max(0.0, min(float(width - 1), x2))
        ny2 = max(0.0, min(float(height - 1), y2))
        # Ensure correct order
        if nx2 < nx1:
            nx1, nx2 = nx2, nx1
        if ny2 < ny1:
            ny1, ny2 = ny2, ny1
        clamped.append([nx1, ny1, nx2, ny2])
    return clamped

import collections

# 确保在文件顶部导入 collections
import collections

def process_val_like(
    val_root: str,
    output_json_path: str,
    ram_ckpt: str,
    gdino_cfg: str,
    gdino_weights: str,
    sample_ratio: int = 10,
    max_per_image: int = 1,
    gdino_box_thr: float = 0.35,
    gdino_text_thr: float = 0.25,
    iou_threshold: float = 0.0,
    log_every: int = 50,
    debug_samples: int = 5,
    vis_dir: str = "",
    exclude_cats: List[str] = None,
    gpu_idx: int = 0,
):
    # ... (模型加载等代码保持不变) ...
    set_seed(42)
    print(f"gpu_idx={gpu_idx}!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!1")

    

    device = f"cuda:{gpu_idx}" if torch.cuda.is_available() else "cpu"
    ram = RAMPlusWrapper(checkpoint=ram_ckpt, image_size=384, device=device)
    gdino = GroundingDINOWrapper(config_path=gdino_cfg, weights_path=gdino_weights, device=device)

    scene_roots = _list_scene_roots(val_root)
    frames: List[Dict[str, Any]] = []

    for scene_root in scene_roots:
        scene_id = os.path.basename(scene_root.rstrip("/"))
        timestamps = _collect_timestamps(scene_root)
        for ts in timestamps:
            wide_dir = os.path.join(scene_root, f"{ts}.wide")
            image_path = os.path.join(wide_dir, "image.png")
            instances_path = os.path.join(wide_dir, "instances.json")
            if not (os.path.exists(image_path) and os.path.exists(instances_path)):
                continue
            frames.append({
                "scene_id": scene_id,
                "timestamp": ts,
                "image_path": image_path,
                "instances_path": instances_path,
            })

    random.shuffle(frames)
    sampled_frames = [f for idx, f in enumerate(frames) if idx % sample_ratio == 0]

    print(f"[CFG] val_root={val_root}")
    print(f"[CFG] sample_ratio={sample_ratio}, max_per_image={max_per_image}, box_thr={gdino_box_thr}, text_thr={gdino_text_thr}, iou_thr={iou_threshold}")
    print(f"[INFO] frames_total={len(frames)}, frames_sampled={len(sampled_frames)}")
    if exclude_cats:
        print(f"[CFG] exclude_cats={exclude_cats}")

    vis_dir = _ensure_dir(vis_dir) if vis_dir else vis_dir

    # #### MODIFICATION: 简化数据结构，不再需要 all_candidate_obj_ids 集合 ####
    matched_results_by_obj = collections.defaultdict(list)

    for idx, f in enumerate(sampled_frames):
        image_path = f["image_path"]
        instances_path = f["instances_path"]
        scene_id = f["scene_id"]
        ts = f["timestamp"]

        ca_boxes_xyxy, ca_obj_ids, ca_categories = _load_instances_boxes_ids_cats(instances_path)

        if exclude_cats:
            kept_boxes, kept_ids, kept_cats = [], [], []
            exclude_terms = [c.lower() for c in exclude_cats]
            for b, oid, cat in zip(ca_boxes_xyxy, ca_obj_ids, ca_categories):
                cat_l = (cat or "").lower()
                if any(term in cat_l for term in exclude_terms):
                    continue
                kept_boxes.append(b)
                kept_ids.append(oid)
                kept_cats.append(cat)
            ca_boxes_xyxy, ca_obj_ids, ca_categories = kept_boxes, kept_ids, kept_cats
        
        # ... (图像加载和模型推理部分保持不变) ...
        try:
            with Image.open(image_path) as img:
                width, height = img.size
        except Exception:
            im = cv2.imread(image_path)
            if im is None: continue
            height, width = im.shape[:2]

        ca_boxes_xyxy = _clamp_boxes_xyxy(ca_boxes_xyxy, width, height)

        tags_en, _tags_zh = ram.infer_tags(image_path)
        if len(tags_en) == 0:
            tags_en = []

        pred_boxes, pred_scores, pred_phrases = gdino.detect_with_text(
            image_path,
            classes=tags_en,
            box_threshold=gdino_box_thr,
            text_threshold=gdino_text_thr,
        )
        
        if max_per_image > 0 and len(pred_boxes) > max_per_image:
            order = np.argsort(-np.array(pred_scores)).tolist()
            keep_idx = order[:max_per_image]
            pred_boxes = [pred_boxes[i] for i in keep_idx]
            pred_scores = [pred_scores[i] for i in keep_idx]
            pred_phrases = [pred_phrases[i] for i in keep_idx]

        match_dict = nms_keep_best_per_pred(ca_boxes_xyxy, pred_boxes, iou_threshold=iou_threshold)

        num_matched_in_frame = 0
        for pred_idx, match_info in match_dict.items():
            ca_idx = match_info.get("best_match_ca_idx")
            if isinstance(ca_idx, int) and 0 <= ca_idx < len(ca_obj_ids):
                matched_obj_id = ca_obj_ids[ca_idx]
                
                match_record = {
                    "scene_id": scene_id,
                    "timestamp": int(ts),
                    "semantic_tag": pred_phrases[pred_idx],
                    "predicted_bbox_xyxy": match_info.get("pred_box"),
                    "iou": match_info.get("iou"),
                    "prediction_score": pred_scores[pred_idx]
                }
                
                matched_results_by_obj[matched_obj_id].append(match_record)
                num_matched_in_frame += 1

        if (idx % log_every) == 0:
            print(f"[PROG] {idx+1}/{len(sampled_frames)} scene={scene_id} ts={ts} Candidates={len(ca_obj_ids)} Matched={num_matched_in_frame}")

        # ... (可视化部分保持不变) ...
        if vis_dir and idx < debug_samples:
            out_name = f"{scene_id}_{ts}.jpg"
            out_path = os.path.join(vis_dir, out_name)
            _draw_vis(image_path, ca_boxes_xyxy, pred_boxes, match_dict, out_path)

    # #### MODIFICATION START: 构造最终的输出对象 ####
    
    # 1. 从结果字典的键中直接生成 "过滤后" (即成功匹配上) 的 obj_id 列表
    filtered_obj_ids = sorted(list(matched_results_by_obj.keys()))

    # 2. 组装最终输出
    final_output = {
        "filtered_obj_ids": filtered_obj_ids,
        "matched_objects_by_id": matched_results_by_obj
    }
    # #### MODIFICATION END ####

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, ensure_ascii=False, indent=2)
    print(f"[DONE] wrote results -> {output_json_path}")
    
    total_matched_instances = sum(len(v) for v in matched_results_by_obj.values())
    # 更新摘要日志，使其更准确
    print(f"[SUM] images_processed={len(sampled_frames)}, unique_matched_ids={len(filtered_obj_ids)}, total_matched_instances={total_matched_instances}")


def main():
    """
    Main entry point for RoboReferCA-1M data processing.
    
    仅支持 VAL 模式：--val-root
    """
    import argparse
    parser = argparse.ArgumentParser("RoboReferCA-1M Process: RAM++ Tags + GroundingDINO Boxes + IoU Multi-to-One Matching")
    # 仅 VAL 模式
    parser.add_argument("--val-root", type=str, required=False, help="val/val_test root or scene root (with *.wide/instances.json)")

    parser.add_argument("--out", type=str, required=True, help="Output JSON file path")

    parser.add_argument("--ram-ckpt", type=str, default="/root/autodl-tmp/hubin/recognize-anything/pretrained/ram_plus_swin_large_14m.pth")
    parser.add_argument("--gdino-cfg", type=str, default="/root/autodl-tmp/hubin/GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py")
    parser.add_argument("--gdino-weights", type=str, default="/root/autodl-tmp/hubin/GroundingDINO/weights/groundingdino_swint_ogc.pth")

    parser.add_argument("--sample-ratio", type=int, default=10, help="Sampling ratio N, approximately 1/N sampling")
    parser.add_argument("--max-per-image", type=int, default=1, help="Maximum number of predicted boxes to keep (sorted by score)")
    parser.add_argument("--gdino-box-thr", type=float, default=0.35)
    parser.add_argument("--gdino-text-thr", type=float, default=0.25)
    parser.add_argument("--iou-thr", type=float, default=0.0)
    parser.add_argument("--log-every", type=int, default=50, help="Print progress every N samples")
    parser.add_argument("--debug-samples", type=int, default=5, help="Save visualizations for first N samples")
    parser.add_argument("--vis-dir", type=str, default="", help="Directory to save debug visualizations (optional)")
    parser.add_argument("--exclude-cats", type=str, default="wall,floor,ceiling,ground,roof",
                        help="Comma-separated categories to exclude from GT (case-insensitive)")
    
    args = parser.parse_args()

    if args.val_root:
        exclude_cats = [c.strip() for c in (args.exclude_cats or "").split(",") if c.strip()]
        process_val_like(
            val_root=args.val_root,
            output_json_path=args.out,
            ram_ckpt=args.ram_ckpt,
            gdino_cfg=args.gdino_cfg,
            gdino_weights=args.gdino_weights,
            sample_ratio=args.sample_ratio,
            max_per_image=args.max_per_image,
            gdino_box_thr=args.gdino_box_thr,
            gdino_text_thr=args.gdino_text_thr,
            iou_threshold=args.iou_thr,
            log_every=args.log_every,
            debug_samples=args.debug_samples,
            vis_dir=args.vis_dir,
            exclude_cats=exclude_cats,
            gpu_idx=gpu_idx,
        )
    else:
        raise SystemExit("Must provide --val-root (VAL/val_test 模式)")


if __name__ == "__main__":
    main()
