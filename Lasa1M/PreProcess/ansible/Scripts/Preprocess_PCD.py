"""
LASA1M数据集点云预处理脚本

该脚本处理RGB-D数据以生成点云和分割掩码。

输入:
- 场景目录，包含多个物体子目录
- 每个物体目录应包含:
  - info.json: 相机参数和时间戳信息
  - wide/: 按时间戳组织的RGB图像
  - gt/: 按时间戳组织的真值深度图像

输出:
- scene.ply: 整个场景的统一点云
- pcds/{obj_id}.ply: 各个物体的独立点云
- mask/{timestamp}.png: 每个时间戳的分割掩码

并行策略:
- 支持CUDA加速的深度图像处理
- 自动检测并使用可用的GPU设备
- 内存优化：及时释放GPU内存，避免内存溢出
- 批量处理：按物体和时间戳分批处理，减少内存占用

性能优化:
- 使用PyTorch张量进行高效的矩阵运算
- GPU内存预热，减少首次计算延迟
- 智能缓存：已存在的场景点云文件将被直接加载
- 进度监控：每10个时间戳报告一次处理进度

使用方法:
    python Preprocess_PCD.py <scene_directory>

示例:
    python Preprocess_PCD.py /path/to/scene_001

注意事项:
- 确保输入目录结构正确
- 建议在有足够内存的机器上运行（推荐16GB+）
- 处理大场景时可能需要较长时间
- 输出文件将覆盖已存在的同名文件
"""

import os
import json
import numpy as np
import cv2
import open3d as o3d
import torch
import sys

# 添加日志支持
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
try:
    from utils import get_logger
    logger = get_logger("Preprocess_PCD")
except ImportError:
    import logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("Preprocess_PCD")

# CUDA设置
_cuda_available = torch.cuda.is_available()
_cuda_count = torch.cuda.device_count() if _cuda_available else 0
DEVICE = "cuda" if _cuda_available and _cuda_count > 0 else "cpu"

logger.info("CUDA可用=%s 设备数量=%d 选择设备=%s", 
           str(_cuda_available), int(_cuda_count), DEVICE)

if DEVICE == "cuda":
    torch.cuda.init()
    _cur = torch.cuda.current_device()
    logger.info("使用CUDA设备 索引=%d 名称=%s", _cur, torch.cuda.get_device_name(_cur))
    # 轻量级预热
    _a = torch.ones((1024, 1024), device=DEVICE)
    _b = torch.matmul(_a, _a)
    del _a, _b
    torch.cuda.synchronize()
    logger.info("CUDA预热完成")

def to_homogeneous(RT):
    """
    将3x4或4x4变换矩阵转换为齐次4x4格式
    
    参数:
        RT: 3x4或4x4变换矩阵
    
    返回:
        4x4齐次变换矩阵
    """
    RT = np.array(RT, dtype=np.float32)
    if RT.shape == (3, 4):
        RT_homo = np.eye(4, dtype=np.float32)
        RT_homo[:3, :] = RT
        return RT_homo
    elif RT.shape == (4, 4):
        return RT
    else:
        raise ValueError("RT形状必须为3x4或4x4")

def get_camera_coords(depth):
    """
    为深度图像生成相机坐标网格
    
    参数:
        depth: 深度图像张量
    
    返回:
        相机坐标网格
    """
    height, width = depth.shape
    device = depth.device
    camera_coords = torch.stack(
        torch.meshgrid(
            torch.arange(0, width, device=device),
            torch.arange(0, height, device=device), indexing="xy"),
        dim=-1)
    return camera_coords

def get_device_tensor(nd, dtype=torch.float32):
    """
    将numpy数组或张量转换为设备张量
    
    参数:
        nd: numpy数组或张量
        dtype: 目标数据类型
    
    返回:
        设备张量
    """
    if isinstance(nd, torch.Tensor):
        return nd.to(dtype=dtype, device=DEVICE)
    return torch.tensor(nd, dtype=dtype, device=DEVICE)

def unproject(depth, K, RT, max_depth=10.0):
    """
    将深度图像反投影到世界坐标
    
    参数:
        depth: (H, W) 深度张量
        K: (3, 3) 相机内参矩阵
        RT: (4, 4) 相机到世界的变换矩阵
        max_depth: 最大有效深度值
    
    返回:
        world_xyz: (H, W, 3) 世界坐标
        valid: (H, W) 有效像素掩码
    """
    camera_coords = get_camera_coords(depth) * depth[..., None]
    intrinsics_4x4 = torch.eye(4, device=depth.device)
    intrinsics_4x4[:3, :3] = torch.tensor(K, device=depth.device, dtype=torch.float32)

    valid = depth > 0
    if max_depth is not None:
        valid &= (depth < max_depth)

    depth = depth[..., None]
    if not isinstance(K, torch.Tensor):
        K = torch.tensor(K, dtype=torch.float32, device=depth.device)
    uvd = torch.cat((camera_coords, depth, torch.ones_like(depth)), dim=-1)

    camera_xyz = torch.linalg.inv(intrinsics_4x4) @ uvd.view(-1, 4).T
    world_xyz = RT @ camera_xyz

    return world_xyz.T[..., :-1].reshape(uvd.shape[0], uvd.shape[1], 3), valid

def project(world_xyz, K, RT):
    """
    将世界坐标投影到图像像素坐标
    
    参数:
        world_xyz: (N, 3) 世界坐标
        K: (3, 3) 内参矩阵
        RT: (4, 4) 世界到相机的外参矩阵
    
    返回:
        u, v: 像素坐标
        depth: 深度值
    """
    pass

def check_points_in_corners(points, corners):
    """
    检查点是否在由8个角点定义的边界框内
    
    参数:
        points: (N, 3) 点坐标
        corners: (8, 3) 边界框角点
    
    返回:
        (N,) 布尔掩码，指示点是否在框内
    """
    min_xyz = np.min(corners, axis=0)
    max_xyz = np.max(corners, axis=0)
    return np.all((points >= min_xyz) & (points <= max_xyz), axis=1)

def create_line_set(corners_np):
    """
    创建边界框可视化的线集
    
    参数:
        corners_np: 边界框角点
    
    返回:
        Open3D线集对象
    """
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 侧边
    ]
    colors_box = [[1, 0, 0] for _ in range(len(lines))]  # 红色线条
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(corners_np)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(colors_box)
    return line_set

def generate_mask_for_timestamp(pcds, time_stamp, obj_dir, info_list):
    """
    为特定时间戳生成分割掩码
    
    参数:
        pcds: 物体点云
        time_stamp: 目标时间戳
        obj_dir: 物体目录路径
        info_list: 所有时间戳的相机信息列表
    
    返回:
        bool: 成功状态
    """
    wide_path = os.path.join(obj_dir, "wide")
    gt_path = os.path.join(obj_dir, "gt")
    
    depth_gt_path = os.path.join(gt_path, time_stamp, "depth.png")
    if not os.path.exists(depth_gt_path):
        return False

    matched_image_path = os.path.join(wide_path, time_stamp, "image.png")
    info = next((item for item in info_list if str(item['timestamp']) == str(time_stamp)), None)
    if info is None:
        return False

    # 读取深度图像获取尺寸
    depth_gt = cv2.imread(depth_gt_path, cv2.IMREAD_UNCHANGED)
    
    # 读取并调整RGB图像大小
    matched_image = cv2.imread(matched_image_path, cv2.IMREAD_COLOR)
    matched_image = cv2.resize(matched_image, (depth_gt.shape[1], depth_gt.shape[0]))
    image_shape = matched_image.shape[:2]  # (height, width)
    
    # 获取相机参数
    RT_tensor = torch.tensor(to_homogeneous(info["gt_RT"]), dtype=torch.float32)
    K = np.array(info["gt_depth_K"], dtype=np.float32)
    
    # 世界到相机变换
    RT_inv = torch.linalg.inv(RT_tensor).cpu().numpy()  # (4,4)
    
    # 将点云转换为齐次坐标
    points_3d_np = np.asarray(pcds.points)
    points_3d_homo = np.concatenate([points_3d_np, np.ones((points_3d_np.shape[0], 1))], axis=1)  # (N,4)
    
    # 变换到相机坐标系
    points_camera = (RT_inv @ points_3d_homo.T).T  # (N,4)
    points_camera = points_camera[:, :3]  # 只取XYZ
    
    # 投影到图像坐标
    X = points_camera[:, 0]
    Y = points_camera[:, 1]
    Z = points_camera[:, 2]
    
    # 过滤有效深度
    valid = Z > 1e-5
    X = X[valid]
    Y = Y[valid]
    Z = Z[valid]
    
    u = K[0, 0] * (X / Z) + K[0, 2]
    v = K[1, 1] * (Y / Z) + K[1, 2]
    
    # 创建掩码
    mask = np.zeros(image_shape, dtype=np.uint8)
    
    # 转换为整数像素坐标
    u_int = np.round(u).astype(np.int32)
    v_int = np.round(v).astype(np.int32)
    
    # 过滤有效像素坐标
    valid_coords = (u_int >= 0) & (u_int < image_shape[1]) & (v_int >= 0) & (v_int < image_shape[0])
    u_valid = u_int[valid_coords]
    v_valid = v_int[valid_coords]
    
    # 为每个投影点绘制圆圈（半径稍微增大）
    for uu, vv in zip(u_valid, v_valid):
        cv2.circle(mask, (uu, vv), 4, 255, -1)
    
    # 保存掩码
    mask_dir_path = os.path.join(obj_dir, "mask")
    os.makedirs(mask_dir_path, exist_ok=True)
    cv2.imwrite(os.path.join(mask_dir_path, f"{time_stamp}.png"), mask)
    print(f"掩码已保存到 {os.path.join(mask_dir_path, f'{time_stamp}.png')}")
    
    return True

def build_scene_point_cloud(scene_dir, max_depth_m=10.0, verbose=True):
    """
    构建整个场景的统一点云
    
    参数:
        scene_dir: 场景目录路径
        max_depth_m: 最大深度阈值（米）
        verbose: 启用详细日志
    
    返回:
        o3d.geometry.PointCloud: 场景点云
    """
    # 检查场景点云是否已存在
    scene_pcds_path = os.path.join(scene_dir, "scene.ply")
    if os.path.exists(scene_pcds_path):
        if verbose:
            logger.info("场景点云已存在，跳过构建: %s", scene_pcds_path)
        loaded_pcd = o3d.io.read_point_cloud(scene_pcds_path)
        # 对已有点云进行下采样：仅保留约 1/3 的点
        loaded_pcd = loaded_pcd.uniform_down_sample(every_k_points=5)
        logger.info("成功加载场景点云并下采样，点数: %d", len(loaded_pcd.points))
        return loaded_pcd
    
    scene_pcds = o3d.geometry.PointCloud()
    
    # 处理所有物体目录
    obj_dirs = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
    logger.info("构建场景点云，%d个物体目录", len(obj_dirs))
    
    processed_objects = 0
    total_points = 0
    
    for i, obj_id in enumerate(obj_dirs):
        obj_dir = os.path.join(scene_dir, obj_id)
        logger.info("处理物体 %d/%d: %s", i+1, len(obj_dirs), obj_id)
        
        info_path = os.path.join(obj_dir, "info.json")
        if not os.path.exists(info_path):
            logger.warning("跳过物体 %s: 缺少info.json", obj_id)
            continue
        
        with open(info_path, 'r') as f:
            info_list = json.load(f)
        
        wide_path = os.path.join(obj_dir, "wide")
        gt_path = os.path.join(obj_dir, "gt")
        
        if not os.path.exists(wide_path) or not os.path.exists(gt_path):
            logger.warning("跳过物体 %s: 缺少wide或gt目录", obj_id)
            continue
        
        # 处理每个时间戳
        timestamps = os.listdir(wide_path)
        obj_points = 0
        
        for j, time_stamp in enumerate(timestamps):
            # if j % 10 == 0:  # 每10个时间戳报告一次进度
            #     logger.info("物体 %s: 处理时间戳 %d/%d", obj_id, j+1, len(timestamps))
            
            depth_gt_path = os.path.join(gt_path, time_stamp, "depth.png")
            if not os.path.exists(depth_gt_path):
                continue
            
            matched_image_path = os.path.join(wide_path, time_stamp, "image.png")
            info = next((item for item in info_list if str(item['timestamp']) == str(time_stamp)), None)
            if info is None:
                continue
            
            depth_gt = cv2.imread(depth_gt_path, cv2.IMREAD_UNCHANGED)
            if depth_gt is None:
                continue
            depth_gt = get_device_tensor(depth_gt, dtype=torch.float32) / 1000.0  # mm → m
            
            matched_image = cv2.imread(matched_image_path, cv2.IMREAD_COLOR)
            if matched_image is None:
                continue
            matched_image = cv2.resize(matched_image, (depth_gt.shape[1], depth_gt.shape[0]))
            matched_image = get_device_tensor(matched_image, dtype=torch.float32)
            
            RT_tensor = get_device_tensor(to_homogeneous(info["gt_RT"]), dtype=torch.float32)
            K = np.array(info["gt_depth_K"], dtype=np.float32)
            
            # 将深度反投影到世界空间
            xyz, valid = unproject(depth_gt, K, RT_tensor, max_depth=max_depth_m)
            xyz = xyz[valid]
            matched_image = matched_image[valid]
            
            if len(xyz) == 0:
                continue
            
            # 转换为numpy（如有必要移至CPU）
            xyz_np = xyz.detach().to("cpu").numpy()
            colors_np = (matched_image / 255.0).detach().to("cpu").numpy()
            
            # 添加到场景点云
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz_np)
            pcd.colors = o3d.utility.Vector3dVector(colors_np)
            scene_pcds.points.extend(pcd.points)
            scene_pcds.colors.extend(pcd.colors)
            
            obj_points += len(xyz_np)
            
            # 清理内存
            del xyz, matched_image, depth_gt
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        processed_objects += 1
        total_points += obj_points
        logger.info("物体 %s 完成，添加 %d 个点，总计 %d 个点", obj_id, obj_points, total_points)
    
    # 对新生成的点云进行下采样：仅保留约 1/3 的点
    if len(scene_pcds.points) > 0:
        scene_pcds = scene_pcds.uniform_down_sample(every_k_points=3)
        # logger.info("场景点云下采样完成，剩余点数: %d", len(scene_pcds.points))
    
    # 保存场景点云
    logger.info("场景点云构建完成，处理了 %d/%d 个物体，下采样后总计 %d 个点", 
               processed_objects, len(obj_dirs), len(scene_pcds.points))
    
    if len(scene_pcds.points) > 0:
        logger.info("保存场景点云到: %s", scene_pcds_path)
        success = o3d.io.write_point_cloud(scene_pcds_path, scene_pcds)
        if success:
            logger.info("成功保存场景点云，点数: %d", len(scene_pcds.points))
        else:
            logger.error("保存场景点云失败: %s", scene_pcds_path)
    else:
        logger.warning("场景点云为空，跳过保存")
    
    return scene_pcds


def segment_object_from_scene(scene_pcds, obj_dir, obj_id):
    """
    从场景点云中分割单个物体点云
    
    参数:
        scene_pcds: 场景点云
        obj_dir: 物体目录路径
        obj_id: 物体标识符
    
    返回:
        o3d.geometry.PointCloud: 物体点云，失败时返回None
    """
    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        return None
    
    with open(info_path, 'r') as f:
        info_list = json.load(f)
    
    # 获取所有时间戳的边界框（转换到世界坐标系）
    all_corners_world = []
    for info in info_list:
        if "corners" not in info or "gt_RT" not in info:
            continue
        corners_cam = np.array(info["corners"], dtype=np.float32)  # (8,3) 相机坐标系
        corners_cam_homo = np.concatenate(
            [corners_cam, np.ones((corners_cam.shape[0], 1), dtype=np.float32)], axis=1
        )  # (8,4)
        RT = to_homogeneous(info["gt_RT"])  # (4,4) 相机->世界
        corners_world = (RT @ corners_cam_homo.T).T[:, :3]  # (8,3)
        all_corners_world.append(corners_world)
    
    if not all_corners_world:
        return None
    
    # 合并所有时间戳的边界框以计算总体AABB（世界坐标系）
    all_corners_world = np.concatenate(all_corners_world, axis=0)  # (N*8, 3)
    min_xyz = np.min(all_corners_world, axis=0)
    max_xyz = np.max(all_corners_world, axis=0)
    
    # 过滤属于此物体的场景点
    scene_points = np.asarray(scene_pcds.points)
    scene_colors = np.asarray(scene_pcds.colors)
    
    in_box_mask = np.all((scene_points >= min_xyz) & (scene_points <= max_xyz), axis=1)
    
    if not np.any(in_box_mask):
        return None
    
    # 创建物体点云
    obj_pcds = o3d.geometry.PointCloud()
    obj_pcds.points = o3d.utility.Vector3dVector(scene_points[in_box_mask])
    obj_pcds.colors = o3d.utility.Vector3dVector(scene_colors[in_box_mask])
    
    return obj_pcds

def save_point_cloud(pcds, output_path):
    """
    保存点云到文件
    
    参数:
        pcds: 要保存的点云
        output_path: 输出文件路径
    
    返回:
        bool: 成功状态
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    success = o3d.io.write_point_cloud(output_path, pcds)
    return success

def generate_masks_for_object(obj_dir, obj_id):
    """
    为物体的所有时间戳生成掩码
    
    参数:
        obj_dir: 物体目录路径
        obj_id: 物体标识符
    
    返回:
        bool: 成功状态
    """
    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        return False
    
    with open(info_path, 'r') as f:
        info_list = json.load(f)
    
    # 加载物体点云
    pcds_path = os.path.join(obj_dir, "pcds", f"{obj_id}.ply")
    if not os.path.exists(pcds_path):
        return False
    
    pcds = o3d.io.read_point_cloud(pcds_path)
    
    wide_path = os.path.join(obj_dir, "wide")
    if not os.path.exists(wide_path):
        return False
    
    # 为每个时间戳生成掩码
    for time_stamp in os.listdir(wide_path):
        generate_mask_for_timestamp(pcds, time_stamp, obj_dir, info_list)
    
    return True

def process_scene(scene_dir):
    """
    处理整个场景：构建点云并生成掩码
    
    参数:
        scene_dir: 场景目录路径
    """
    scene_name = os.path.basename(scene_dir)
    logger.info("开始场景处理: %s", scene_dir)
    
    # 1. 构建统一场景点云
    scene_pcds = build_scene_point_cloud(scene_dir)
    if scene_pcds is None or len(scene_pcds.points) == 0:
        logger.error("场景点云构建失败: %s", scene_dir)
        return
    logger.info("场景点云构建成功，点数: %d", len(scene_pcds.points))
    
    # 2. 为每个物体分割点云
    obj_dirs = [d for d in os.listdir(scene_dir) if os.path.isdir(os.path.join(scene_dir, d))]
    logger.info("场景 %s 包含 %d 个物体目录", scene_name, len(obj_dirs))
    
    processed_count = 0
    for obj_id in obj_dirs:
        obj_dir = os.path.join(scene_dir, obj_id)
        logger.info("处理物体: %s", obj_id)
        
        # 从场景点云中分割物体
        obj_pcds = segment_object_from_scene(scene_pcds, obj_dir, obj_id)
        if obj_pcds is None:
            logger.warning("物体 %s 分割失败", obj_id)
            continue
        
        # 保存物体点云
        pcds_dir_path = os.path.join(obj_dir, "pcds")
        output_path = os.path.join(pcds_dir_path, f"{obj_id}.ply")
        if save_point_cloud(obj_pcds, output_path):
            logger.info("物体点云已保存到: %s，点数: %d", output_path, len(obj_pcds.points))
            
            # 生成掩码
            mask_success = generate_masks_for_object(obj_dir, obj_id)
            if mask_success:
                logger.info("物体 %s 掩码生成成功", obj_id)
                processed_count += 1
            else:
                logger.warning("物体 %s 掩码生成失败", obj_id)
        else:
            logger.error("物体点云保存失败: %s", output_path)
    
    logger.info("场景 %s 处理完成，成功处理 %d/%d 个物体", 
               scene_name, processed_count, len(obj_dirs))
