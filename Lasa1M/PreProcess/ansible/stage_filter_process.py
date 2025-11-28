import os
import json
from typing import List, Optional

from pipeline_utils import ensure_dir, get_logger


def _call_process_val_like(image_root: str,
                           out_json_path: str,
                           ram_ckpt: str,
                           gdino_cfg: str,
                           gdino_weights: str,
                           sample_ratio: int,
                           max_per_image: int,
                           gdino_box_thr: float,
                           gdino_text_thr: float,
                           iou_thr: float,
                           log_every: int,
                           debug_samples: int,
                           vis_dir: str,
                           exclude_cats: Optional[str],
                           gpu_idx: int) -> bool:
    """
    调用CA-1M-Filter脚本的process_val_like函数进行图像过滤处理。
    
    Args:
        image_root: 图像根目录路径
        out_json_path: 输出JSON文件路径
        ram_ckpt: RAM模型检查点路径
        gdino_cfg: GroundingDINO配置文件路径
        gdino_weights: GroundingDINO权重文件路径
        sample_ratio: 采样比例
        max_per_image: 每张图像最大检测数量
        gdino_box_thr: GroundingDINO边界框阈值
        gdino_text_thr: GroundingDINO文本阈值
        iou_thr: IoU阈值
        log_every: 日志输出间隔
        debug_samples: 调试样本数量
        vis_dir: 可视化输出目录
        exclude_cats: 要排除的类别，逗号分隔的字符串
        
    Returns:
        bool: 处理是否成功
    """
    logger = get_logger("_call_process_val_like")
    logger.info("开始加载CA-1M-Filter脚本模块")
    
    try:
        import importlib.util
        script_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "Script", "CA-1M-Filter.py"))
        logger.info("脚本路径: %s", script_path)
        
        spec = importlib.util.spec_from_file_location("ca1m_filter_module", script_path)
        if spec is None or spec.loader is None:
            logger.error("无法创建模块规范或加载器为空")
            return False
            
        logger.info("成功创建模块规范，开始加载模块")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[attr-defined]
        logger.info("成功加载CA-1M-Filter模块")
    except Exception as e:
        logger.error("加载CA-1M-Filter模块失败: %s", str(e))
        return False

    fn = getattr(mod, "process_val_like", None)
    if fn is None:
        logger.error("未找到process_val_like函数")
        return False
    
    logger.info("成功获取process_val_like函数")

    excludes: Optional[List[str]] = None
    if exclude_cats is not None:
        try:
            excludes = [c.strip() for c in str(exclude_cats).split(',') if c.strip()]
            logger.info("解析排除类别: %s", excludes)
        except Exception as e:
            logger.warning("解析排除类别失败: %s", str(e))
            excludes = None

    logger.info("开始执行process_val_like函数，参数: image_root=%s, out_json_path=%s", image_root, out_json_path)
    try:
        corrected_gpu_idx = 0

        fn(
            val_root=str(image_root),
            output_json_path=str(out_json_path),
            ram_ckpt=str(ram_ckpt),
            gdino_cfg=str(gdino_cfg),
            gdino_weights=str(gdino_weights),
            sample_ratio=int(sample_ratio),
            max_per_image=int(max_per_image),
            gdino_box_thr=float(gdino_box_thr),
            gdino_text_thr=float(gdino_text_thr),
            iou_threshold=float(iou_thr),
            log_every=int(log_every),
            debug_samples=int(debug_samples),
            vis_dir=str(vis_dir or ""),
            exclude_cats=excludes,
            gpu_idx=corrected_gpu_idx,
        )
        logger.info("process_val_like函数执行成功")
        return True
    except Exception as e:
        logger.error("process_val_like函数执行失败: %s", str(e))
        return False


def run_filter_for_scene(scene_dir: str,
                        #  out_dir: Optional[str],
                         ram_ckpt: str,
                         gdino_cfg: str,
                         gdino_weights: str,
                         sample_ratio: int,
                         max_per_image: int,
                         gdino_box_thr: float,
                         gdino_text_thr: float,
                         iou_thr: float,
                         log_every: int,
                         debug_samples: int,
                         vis_dir: str,
                         exclude_cats: Optional[str],
                         gpu_idx: int) -> bool:
    """
    对单个场景执行CA-1M过滤处理。
    
    Args:
        scene_dir: 场景目录路径
        out_dir: 输出目录路径，如果为None则使用场景目录下的默认路径
        ram_ckpt: RAM模型检查点路径
        gdino_cfg: GroundingDINO配置文件路径
        gdino_weights: GroundingDINO权重文件路径
        sample_ratio: 采样比例
        max_per_image: 每张图像最大检测数量
        gdino_box_thr: GroundingDINO边界框阈值
        gdino_text_thr: GroundingDINO文本阈值
        iou_thr: IoU阈值
        log_every: 日志输出间隔
        debug_samples: 调试样本数量
        vis_dir: 可视化输出目录
        exclude_cats: 要排除的类别，逗号分隔的字符串
        
    Returns:
        bool: 处理是否成功
    """
    logger = get_logger("stage_filter_process")
    scene_name = os.path.basename(scene_dir.rstrip('/'))
    logger.info("开始处理场景: %s", scene_name)

    out_json = os.path.join(scene_dir, "ca1m_filter.json")

    logger.info("输出JSON文件路径: %s", out_json)
    logger.info("开始调用_call_process_val_like函数")
    logger.info("处理参数 - sample_ratio: %d, max_per_image: %d, gdino_box_thr: %.3f, gdino_text_thr: %.3f, iou_thr: %.3f", 
                sample_ratio, max_per_image, gdino_box_thr, gdino_text_thr, iou_thr)
    
    ok = _call_process_val_like(
        image_root=scene_dir,
        out_json_path=out_json,
        ram_ckpt=ram_ckpt,
        gdino_cfg=gdino_cfg,
        gdino_weights=gdino_weights,
        sample_ratio=sample_ratio,
        max_per_image=max_per_image,
        gdino_box_thr=gdino_box_thr,
        gdino_text_thr=gdino_text_thr,
        iou_thr=iou_thr,
        log_every=log_every,
        debug_samples=debug_samples,
        vis_dir=vis_dir,
        exclude_cats=exclude_cats,
        gpu_idx=gpu_idx,
    )
    
    if ok:
        logger.info("场景过滤处理成功 - scene: %s, output: %s", scene_dir, out_json)
        # 检查输出文件是否存在
        if os.path.exists(out_json):
            logger.info("输出文件已生成: %s", out_json)
        else:
            logger.warning("输出文件未找到: %s", out_json)
    else:
        logger.error("场景过滤处理失败 - scene: %s", scene_dir)
    
    return bool(ok)
