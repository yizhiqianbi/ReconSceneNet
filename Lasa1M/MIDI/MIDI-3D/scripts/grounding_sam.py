"""
grounding_sam.py

本脚本用于实现基于Grounding DINO和Segment Anything（SAM）的多类别目标检测与实例分割，支持零样本（zero-shot）检测与语义分割。可以通过命令行直接运行，生成分割可视化结果。

核心流程如下：
1. 使用Grounding DINO对输入图片进行零样本目标检测（即输入标签列表，模型自动识别这些标签的目标在图片的区域）。
2. 检测结果作为SAM的输入，SAM针对每个检测框输出二值掩码，实现实例分割。
3. 输出每一个目标的分割掩码，并生成对应的彩色分割可视化图片。

主要模块和函数说明：

- create_palette(): 创建用于丰富分割可视化的调色板。
- BoundingBox与DetectionResult: 用于表示检测框和检测结果的结构体。
- mask_to_polygon和polygon_to_mask: 二值掩码与多边形边界的互转，可以用于掩码精细化处理。
- refine_masks(): 可选的掩码多边形细化处理，提升分割掩码质量。
- prepare_model(): 加载Grounding DINO和SAM（含processor和分割器）模型和推理pipeline。
- detect(): 对图片和类别集进行zero-shot检测，输出目标检测结果。
- segment(): 对检测结果的每个目标做SAM实例分割，输出掩码。
- grounded_segmentation(): 综合调用上述过程，生成最终分割可视化和结构化分割结果。
- plot_segmentation(): 将每个目标的掩码合成为彩色分割图像。

如何使用命令行运行：
```
python grounding_sam.py --image <输入图片路径或URL> --labels <类别1> <类别2> ... --output <输出目录> [--threshold <置信度>]
```
例子:
```
python grounding_sam.py --image example.jpg --labels chair table bottle --output ./output_dir
```
脚本会自动生成分割可视化图片segmentation.png在output目录下。

代码如下：
"""

import argparse
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import requests
import torch
from PIL import Image
from transformers import AutoModelForMaskGeneration, AutoProcessor, pipeline


def create_palette():
    """
    创建用于分割可视化的调色板。
    前24个为常见区分色，其余补零，满足PIL要求的768维长度。
    """
    palette = [
        0,0,0,      # 0: 黑色
        255,0,0,    # 1: 红色
        0,255,0,    # 2: 绿色
        0,0,255,    # 3: 蓝色
        255,255,0,  # 4: 黄色
        255,0,255,  # 5: 洋红
        0,255,255,  # 6: 青色
        128,0,0,    # 7: 深红
        0,128,0,    # 8: 深绿
        0,0,128,    # 9: 深蓝
        128,128,0,  # 10
        128,0,128,  # 11
        0,128,128,  # 12
        64,0,0,     # 13
        0,64,0,     # 14
        0,0,64,     # 15
        64,64,0,    # 16
        64,0,64,    # 17
        0,64,64,    # 18
        192,192,192,# 19: 亮灰
        128,128,128,# 20: 灰
        255,165,0,  # 21: 橙
        75,0,130,   # 22: 靛青
        238,130,238 # 23: 紫罗兰
    ]
    palette.extend([0] * (768 - len(palette)))
    return palette

PALETTE = create_palette()


@dataclass
class BoundingBox:
    """
    存储检测框坐标。
    """
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def xyxy(self) -> List[float]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]


@dataclass
class DetectionResult:
    """
    存储单个检测目标（类别、得分、检测框、掩码）。
    """
    score: Optional[float] = None
    label: Optional[str] = None
    box: Optional[BoundingBox] = None
    mask: Optional[np.array] = None

    @classmethod
    def from_dict(cls, detection_dict: Dict) -> "DetectionResult":
        return cls(
            score=detection_dict["score"],
            label=detection_dict["label"],
            box=BoundingBox(
                xmin=detection_dict["box"]["xmin"],
                ymin=detection_dict["box"]["ymin"],
                xmax=detection_dict["box"]["xmax"],
                ymax=detection_dict["box"]["ymax"],
            ),
        )


def mask_to_polygon(mask: np.ndarray) -> List[List[int]]:
    """
    将二值掩码转为多边形边界点列表。
    """
    contours, _ = cv2.findContours(
        mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    largest_contour = max(contours, key=cv2.contourArea)
    polygon = largest_contour.reshape(-1, 2).tolist()
    return polygon

def polygon_to_mask(
    polygon: List[Tuple[int, int]], image_shape: Tuple[int, int]
) -> np.ndarray:
    """
    将多边形顶点填充为掩码。
    """
    mask = np.zeros(image_shape, dtype=np.uint8)
    pts = np.array(polygon, dtype=np.int32)
    cv2.fillPoly(mask, [pts], color=(255,))
    return mask

def load_image(image_str: str) -> Image.Image:
    """
    从本地文件或URL加载图片并转为RGB。
    """
    if image_str.startswith("http"):
        image = Image.open(requests.get(image_str, stream=True).raw).convert("RGB")
    else:
        image = Image.open(image_str).convert("RGB")
    return image

def get_boxes(results: List[DetectionResult]) -> List[List[List[float]]]:
    """
    从检测结果列表提取出检测框。
    """
    boxes = []
    for result in results:
        xyxy = result.box.xyxy
        boxes.append(xyxy)
    return [boxes]

def refine_masks(
    masks: torch.BoolTensor, polygon_refinement: bool = False
) -> List[np.ndarray]:
    """
    掩码张量转为ndarray列表，如指定则进行多边形化细化。
    """
    masks = masks.cpu().float()
    masks = masks.permute(0, 2, 3, 1)
    masks = masks.mean(axis=-1)
    masks = (masks > 0).int()
    masks = masks.numpy().astype(np.uint8)
    masks = list(masks)

    if polygon_refinement:
        for idx, mask in enumerate(masks):
            shape = mask.shape
            polygon = mask_to_polygon(mask)
            mask = polygon_to_mask(polygon, shape)
            masks[idx] = mask
    return masks

def generate_colored_segmentation(label_image):
    """
    给定label映射生成分割彩色可视化PIL图片。
    """
    label_image_pil = Image.fromarray(label_image.astype(np.uint8), mode="P")
    palette = create_palette()
    label_image_pil.putpalette(palette)
    return label_image_pil

def plot_segmentation(image, detections):
    """
    合并每个检测掩码为分割标签图像，并可视化。
    """
    seg_map = np.zeros(image.size[::-1], dtype=np.uint8)
    for i, detection in enumerate(detections):
        mask = detection.mask
        seg_map[mask > 0] = i + 1
    seg_map_pil = generate_colored_segmentation(seg_map)
    return seg_map_pil

def prepare_model(
    device: str = "cuda",
    detector_id: Optional[str] = None,
    segmenter_id: Optional[str] = None,
):
    """
    加载Grounding DINO对象检测pipeline和SAM分割模型。
    支持可选自定义权重ID。
    """
    detector_id = (
        detector_id if detector_id is not None else "IDEA-Research/grounding-dino-tiny"
    )
    object_detector = pipeline(
        model=detector_id, task="zero-shot-object-detection", device=device
    )
    segmenter_id = segmenter_id if segmenter_id is not None else "facebook/sam-vit-base"
    processor = AutoProcessor.from_pretrained(segmenter_id)
    segmentator = AutoModelForMaskGeneration.from_pretrained(segmenter_id).to(device)
    return object_detector, processor, segmentator

def detect(
    object_detector: Any,
    image: Image.Image,
    labels: List[str],
    threshold: float = 0.3,
) -> List[DetectionResult]:
    """
    用Grounding DINO对输入图片做zero-shot检测, 按候选类别输出检测结果。
    """
    labels = [label if label.endswith(".") else label + "." for label in labels]
    results = object_detector(image, candidate_labels=labels, threshold=threshold)
    results = [DetectionResult.from_dict(result) for result in results]
    return results

def segment(
    processor: Any,
    segmentator: Any,
    image: Image.Image,
    boxes: Optional[List[List[List[float]]]] = None,
    detection_results: Optional[List[DetectionResult]] = None,
    polygon_refinement: bool = False,
) -> List[DetectionResult]:
    """
    用SAM根据检测框生成掩码，并写回DetectionResult.mask。
    """
    if detection_results is None and boxes is None:
        raise ValueError(
            "Either detection_results or detection_boxes must be provided."
        )
    if boxes is None:
        boxes = get_boxes(detection_results)
    inputs = processor(images=image, input_boxes=boxes, return_tensors="pt").to(
        segmentator.device, segmentator.dtype
    )
    outputs = segmentator(**inputs)
    masks = processor.post_process_masks(
        masks=outputs.pred_masks,
        original_sizes=inputs.original_sizes,
        reshaped_input_sizes=inputs.reshaped_input_sizes,
    )[0]
    masks = refine_masks(masks, polygon_refinement)
    if detection_results is None:
        detection_results = [DetectionResult() for _ in masks]
    for detection_result, mask in zip(detection_results, masks):
        detection_result.mask = mask
    return detection_results

def grounded_segmentation(
    object_detector,
    processor,
    segmentator,
    image: Union[Image.Image, str],
    labels: Union[str, List[str]],
    threshold: float = 0.3,
    polygon_refinement: bool = False,
) -> Tuple[np.ndarray, List[DetectionResult], Image.Image]:
    """
    输入图像和标签清单，输出原图、分割结构结果和可视化分割图。
    """
    if isinstance(image, str):
        image = load_image(image)
    if isinstance(labels, str):
        labels = labels.split(",")
    detections = detect(object_detector, image, labels, threshold)
    detections = segment(
        processor,
        segmentator,
        image,
        detection_results=detections,
        polygon_refinement=polygon_refinement,
    )
    seg_map_pil = plot_segmentation(image, detections)
    return np.array(image), detections, seg_map_pil

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="基于Grounding DINO和SAM的多目标分割脚本。")
    parser.add_argument("--image", type=str, required=True, help="输入图片路径或URL")
    parser.add_argument("--labels", type=str, nargs="+", required=True, help="检测类别列表")
    parser.add_argument("--output", type=str, default="./", help="输出目录")
    parser.add_argument("--threshold", type=float, default=0.3, help="检测置信度阈值")
    parser.add_argument(
        "--detector_id", type=str, default="IDEA-Research/grounding-dino-base"
    )
    parser.add_argument("--segmenter_id", type=str, default="facebook/sam-vit-base")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    object_detector, processor, segmentator = prepare_model(
        device=device, detector_id=args.detector_id, segmenter_id=args.segmenter_id
    )

    image_array, detections, seg_map_pil = grounded_segmentation(
        object_detector,
        processor,
        segmentator,
        image=args.image,
        labels=args.labels,
        threshold=args.threshold,
        polygon_refinement=True,
    )

    os.makedirs(args.output, exist_ok=True)
    seg_map_pil.save(os.path.join(args.output, "segmentation.png"))
