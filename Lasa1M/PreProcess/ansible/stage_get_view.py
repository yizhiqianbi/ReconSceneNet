from __future__ import annotations

import os
from typing import List

import cv2
import numpy as np

from pipeline_utils import get_logger


def _list_object_dirs_with_mask(root_dir: str, mask_source: str) -> List[str]:
    """查找包含 masked_image/<mask_source> 的对象目录。
    兼容两种层级：
    - <obj_dir>/masked_image/<mask_source>/
    - <scene>/<obj_dir>/masked_image/<mask_source>/
    """
    results: List[str] = []
    if not os.path.isdir(root_dir):
        return results

    # 若当前就是对象目录
    if os.path.isdir(os.path.join(root_dir, "masked_image", mask_source)):
        results.append(root_dir)
        return results

    # 否则查找子目录
    for name in sorted(os.listdir(root_dir)):
        p = os.path.join(root_dir, name)
        if not os.path.isdir(p):
            continue
        if os.path.isdir(os.path.join(p, "masked_image", mask_source)):
            results.append(p)
    return results


def _get_pngs(dir_path: str) -> List[str]:
    try:
        files = [os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.lower().endswith(".png")]
        files.sort()
        return files
    except Exception:
        return []


def _rebuild_masked_from_raw_masks(obj_dir: str, mask_source: str, raw_subdir: str = "raw_jpg") -> int:
    """基于 <obj_dir>/<mask_source> 的二值掩码和 <obj_dir>/raw_jpg 的原图，
    重新合成 <obj_dir>/masked_image/<mask_source> 下的前景图（背景置零）。
    返回写入的文件数量。
    """
    logger = get_logger("stage_get_view")
    raw_dir = os.path.join(obj_dir, raw_subdir)
    mask_dir = os.path.join(obj_dir, mask_source)
    out_dir = os.path.join(obj_dir, "masked_image", mask_source)
    if not os.path.isdir(raw_dir) or not os.path.isdir(mask_dir):
        return 0
    os.makedirs(out_dir, exist_ok=True)

    # 建立原图索引（无后缀匹配）
    raw_map = {}
    try:
        for f in os.listdir(raw_dir):
            fl = f.lower()
            if fl.endswith((".jpg", ".jpeg", ".png")):
                stem = os.path.splitext(f)[0]
                raw_map[stem] = os.path.join(raw_dir, f)
    except Exception:
        pass

    written = 0
    try:
        masks = [f for f in os.listdir(mask_dir) if f.lower().endswith(".png")]
        masks.sort()
    except Exception:
        masks = []

    for mf in masks:
        stem = os.path.splitext(mf)[0]
        raw_path = raw_map.get(stem)
        if not raw_path:
            continue
        raw = cv2.imread(raw_path, cv2.IMREAD_COLOR)
        mask = cv2.imread(os.path.join(mask_dir, mf), cv2.IMREAD_GRAYSCALE)
        if raw is None or mask is None:
            continue
        h, w = raw.shape[:2]
        mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        out = raw.copy()
        out[mask_resized == 0] = 0
        out_path = os.path.join(out_dir, stem + ".png")
        try:
            cv2.imwrite(out_path, out)
            written += 1
        except Exception:
            continue
    if written > 0:
        logger.info("rebuild masked: %s -> %d files", out_dir, int(written))
    return written


def _compute_coverage_and_edge(mask: np.ndarray) -> tuple[float, int]:
    """返回 (覆盖率百分比, 边界前景像素数)。mask 为灰度图，前景>0。
    边界像素定义：位于图像四条边上的前景像素。
    """
    h, w = mask.shape[:2]
    fg = mask > 0
    area_fg = int(np.count_nonzero(fg))
    coverage = (float(area_fg) / float(max(1, h * w))) * 100.0

    # 统计边界前景像素
    border = np.zeros_like(fg, dtype=bool)
    if w > 0:
        border[:, 0] |= fg[:, 0]
    if w > 1:
        border[:, w - 1] |= fg[:, w - 1]
    if h > 0:
        border[0, :] |= fg[0, :]
    if h > 1:
        border[h - 1, :] |= fg[h - 1, :]
    edge_fg = int(np.count_nonzero(border))
    return coverage, edge_fg


def _is_single_connected_component(mask: np.ndarray) -> bool:
    """判断 mask 是否恰好只有一个连通前景区域。
    使用 8 连通；若连通分量数量(不含背景) == 1 则返回 True。
    """
    bin_img = (mask > 0).astype(np.uint8)
    if bin_img.max() == 0:
        return False
    num_labels, labels = cv2.connectedComponents(bin_img, connectivity=8)
    # num_labels 包含背景，前景个数为 num_labels-1
    return (num_labels - 1) == 1


def _evenly_keep_n(files: List[str], n: int) -> List[str]:
    if len(files) <= n:
        return files
    idxs = np.linspace(0, len(files) - 1, num=n, dtype=int).tolist()
    keep = [files[i] for i in idxs]
    return keep


def run_get_view_for_scene(
    scene_dir: str,
    mask_source: str = "sam_mask_sam2",
    min_coverage: float = 0.4,        # 删除覆盖率 <= 0.4%
    max_coverage: float = 70.0,       # 删除覆盖率 >= 70%
    max_edge_pixels: int = 20,        # 删除边界前景像素数 > 20
    single_component_only: bool = True,  # 要求恰好一个连通区域
    max_images_after: int = 10,       # 多于此数量时均匀 downsample 到该数
    rebuild_masked: bool = False,     # 跑之前是否根据 raw_jpg 与 <mask_source> 重建 masked_image/<mask_source>
) -> None:
    """对单个 scene 的所有对象执行视图过滤。

    操作：直接对 masked_image/<mask_source> 内 PNG 进行删除；最后按需要下采样到 max_images_after。
    """
    logger = get_logger("stage_get_view")

    obj_dirs = _list_object_dirs_with_mask(scene_dir, mask_source)
    logger.info("get_view scene=%s objects=%d mask_source=%s", scene_dir, int(len(obj_dirs)), str(mask_source))

    for obj_dir in obj_dirs:
        # 可选：先重建 masked 图片（覆盖写入，恢复被删除的图）
        if rebuild_masked:
            _rebuild_masked_from_raw_masks(obj_dir, mask_source)

        mask_dir = os.path.join(obj_dir, "masked_image", mask_source)
        pngs = _get_pngs(mask_dir)
        if len(pngs) == 0:
            continue

        # 逐张判定需要删除的图片
        to_delete: List[str] = []
        for p in pngs:
            mask = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                to_delete.append(p)
                continue
            coverage, edge = _compute_coverage_and_edge(mask)
            # 规则 1：覆盖率过大或过小
            if coverage >= float(max_coverage) or coverage <= float(min_coverage):
                to_delete.append(p)
                continue
            # 规则 2：边界前景像素数超限
            if int(edge) > int(max_edge_pixels):
                to_delete.append(p)
                continue
            # 规则 3：不是单连通前景
            if single_component_only and not _is_single_connected_component(mask):
                to_delete.append(p)
                continue

        # 执行删除
        for p in to_delete:
            try:
                os.remove(p)
            except Exception:
                pass

        # 下采样剩余到 N 张
        remain = _get_pngs(mask_dir)
        if len(remain) > int(max_images_after):
            keep = set(_evenly_keep_n(remain, int(max_images_after)))
            for p in remain:
                if p not in keep:
                    try:
                        os.remove(p)
                    except Exception:
                        pass
        logger.info("get_view object done: %s deleted=%d remain=%d", obj_dir, int(len(to_delete)), int(len(_get_pngs(mask_dir))))


