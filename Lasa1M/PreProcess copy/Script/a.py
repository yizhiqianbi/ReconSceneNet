import os
import json
import numpy as np
import cv2
import open3d as o3d
import torch

def to_homogeneous(RT):
    RT = np.array(RT, dtype=np.float32)
    if RT.shape == (3, 4):
        RT_homo = np.eye(4, dtype=np.float32)
        RT_homo[:3, :] = RT
        return RT_homo
    elif RT.shape == (4, 4):
        return RT
    else:
        raise ValueError("RT shape must be 3x4 or 4x4")

def get_camera_coords(depth):
    height, width = depth.shape
    device = depth.device
    camera_coords = torch.stack(
        torch.meshgrid(
            torch.arange(0, width, device=device),
            torch.arange(0, height, device=device), indexing="xy"),
        dim=-1)
    return camera_coords

def unproject(depth, K, RT, max_depth=10.0):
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
    Project world_xyz (N,3) to image pixel coordinates (u, v) and depth d
    K: (3, 3) intrinsic matrix
    RT: (4, 4) world-to-camera extrinsic matrix
    """
    pass

def check_points_in_corners(points, corners):
    """
    批量判断 points 是否在 8 个角点定义的包围盒内
    :param points: (N,3)
    :param corners: (8,3)
    :return: (N,) bool mask
    """
    min_xyz = np.min(corners, axis=0)
    max_xyz = np.max(corners, axis=0)
    return np.all((points >= min_xyz) & (points <= max_xyz), axis=1)

def create_line_set(corners_np):
    """创建边界框的线集"""
    lines = [
        [0, 1], [1, 2], [2, 3], [3, 0],  # 底面
        [4, 5], [5, 6], [6, 7], [7, 4],  # 顶面
        [0, 4], [1, 5], [2, 6], [3, 7]   # 侧面
    ]
    colors_box = [[1, 0, 0] for _ in range(len(lines))]  # Red lines
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(corners_np)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector(colors_box)
    return line_set

def generate_mask_for_timestamp(pcds, time_stamp, obj_dir, info_list):
    """为指定时间戳生成分割mask"""
    wide_path = os.path.join(obj_dir, "wide")
    gt_path = os.path.join(obj_dir, "gt")
    
    depth_gt_path = os.path.join(gt_path, time_stamp, "depth.png")
    if not os.path.exists(depth_gt_path):
        return False

    matched_image_path = os.path.join(wide_path, time_stamp, "image.png")
    info = next((item for item in info_list if str(item['timestamp']) == str(time_stamp)), None)
    if info is None:
        return False

    # 读取深度图获取尺寸
    depth_gt = cv2.imread(depth_gt_path, cv2.IMREAD_UNCHANGED)
    
    # 读取图像并调整尺寸
    matched_image = cv2.imread(matched_image_path, cv2.IMREAD_COLOR)
    matched_image = cv2.resize(matched_image, (depth_gt.shape[1], depth_gt.shape[0]))
    image_shape = matched_image.shape[:2]  # (height, width)
    
    # 获取相机参数
    RT_tensor = torch.tensor(to_homogeneous(info["gt_RT"]), dtype=torch.float32)
    K = np.array(info["gt_depth_K"], dtype=np.float32)
    
    # 世界坐标 → 相机坐标
    RT_inv = torch.linalg.inv(RT_tensor).cpu().numpy()  # (4,4)
    
    # 点云齐次化 (N,4)
    points_3d_np = np.asarray(pcds.points)  # 转为numpy数组
    points_3d_homo = np.concatenate([points_3d_np, np.ones((points_3d_np.shape[0], 1))], axis=1)  # (N,4)
    
    # 世界坐标 → 相机坐标 (N,4)
    points_camera = (RT_inv @ points_3d_homo.T).T  # (N,4)
    
    # 取前三维 (X,Y,Z)
    points_camera = points_camera[:, :3]
    
    # 相机坐标 → 像素坐标
    X = points_camera[:, 0]
    Y = points_camera[:, 1]
    Z = points_camera[:, 2]
    
    # 避免除以0或负值深度
    valid = Z > 1e-5
    X = X[valid]
    Y = Y[valid]
    Z = Z[valid]
    
    u = K[0, 0] * (X / Z) + K[0, 2]
    v = K[1, 1] * (Y / Z) + K[1, 2]
    
    # 创建mask
    mask = np.zeros(image_shape, dtype=np.uint8)
    
    # 向量化处理
    u_int = np.round(u).astype(np.int32)
    v_int = np.round(v).astype(np.int32)
    
    # 批量筛选有效像素坐标
    valid_coords = (u_int >= 0) & (u_int < image_shape[1]) & (v_int >= 0) & (v_int < image_shape[0])
    u_valid = u_int[valid_coords]
    v_valid = v_int[valid_coords]
    
    # 批量绘制圆形
    for uu, vv in zip(u_valid, v_valid):
        cv2.circle(mask, (uu, vv), 3, 255, -1)
    
    # 保存mask
    mask_dir_path = os.path.join(obj_dir, "mask")
    if not os.path.exists(mask_dir_path):
        os.makedirs(mask_dir_path)
    cv2.imwrite(os.path.join(mask_dir_path, f"{time_stamp}.png"), mask)
    print(f"save mask to {os.path.join(mask_dir_path, f'{time_stamp}.png')}")
    
    return True

def build_scene_point_cloud(scene_dir, max_depth_m=10.0, verbose=True):
    """为整个场景构建统一的点云"""
    scene_pcds = o3d.geometry.PointCloud()
    
    # 检查场景点云是否已存在
    scene_pcds_path = os.path.join(scene_dir, "scene.ply")
    if os.path.exists(scene_pcds_path):
        if verbose:
            print(f"场景点云已存在，直接加载: {scene_pcds_path}")
        return o3d.io.read_point_cloud(scene_pcds_path)
    
    # 遍历所有对象目录
    for obj_id in os.listdir(scene_dir):
        obj_dir = os.path.join(scene_dir, obj_id)
        if not os.path.isdir(obj_dir):
            continue
            
        info_path = os.path.join(obj_dir, "info.json")
        if not os.path.exists(info_path):
            continue
        
        with open(info_path, 'r') as f:
            info_list = json.load(f)
        
        wide_path = os.path.join(obj_dir, "wide")
        gt_path = os.path.join(obj_dir, "gt")
        
        if not os.path.exists(wide_path) or not os.path.exists(gt_path):
            continue
        
        # 处理每个时间戳
        for time_stamp in os.listdir(wide_path):
            depth_gt_path = os.path.join(gt_path, time_stamp, "depth.png")
            if not os.path.exists(depth_gt_path):
                continue
            
            matched_image_path = os.path.join(wide_path, time_stamp, "image.png")
            info = next((item for item in info_list if str(item['timestamp']) == str(time_stamp)), None)
            if info is None:
                continue
            
            depth_gt = cv2.imread(depth_gt_path, cv2.IMREAD_UNCHANGED)
            depth_gt = torch.tensor(depth_gt, dtype=torch.float32) / 1000.0  # mm → m
            
            matched_image = cv2.imread(matched_image_path, cv2.IMREAD_COLOR)
            matched_image = cv2.resize(matched_image, (depth_gt.shape[1], depth_gt.shape[0]))
            matched_image = torch.tensor(matched_image, dtype=torch.float32)
            
            RT_tensor = torch.tensor(to_homogeneous(info["gt_RT"]), dtype=torch.float32)
            K = np.array(info["gt_depth_K"], dtype=np.float32)
            
            # 反投影深度到世界空间
            xyz, valid = unproject(depth_gt, K, RT_tensor, max_depth=max_depth_m)
            xyz = xyz[valid]
            matched_image = matched_image[valid]
            
            # 转换为numpy
            xyz_np = xyz.cpu().numpy()
            colors_np = (matched_image / 255.0).cpu().numpy()
            
            # 聚合到场景点云
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(xyz_np)
            pcd.colors = o3d.utility.Vector3dVector(colors_np)
            scene_pcds.points.extend(pcd.points)
            scene_pcds.colors.extend(pcd.colors)
    
    # 保存场景点云
    if len(scene_pcds.points) > 0:
        o3d.io.write_point_cloud(scene_pcds_path, scene_pcds)
        if verbose:
            print(f"保存场景点云到: {scene_pcds_path}")
    
    return scene_pcds

def segment_object_from_scene(scene_pcds, obj_dir, obj_id):
    """从场景点云中分割出单个对象的点云"""
    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        return None
    
    with open(info_path, 'r') as f:
        info_list = json.load(f)
    
    # 获取所有时间戳的边界框
    all_corners = []
    for info in info_list:
        corners = np.array(info["corners"], dtype=np.float32)  # (8,3)
        all_corners.append(corners)
    
    if not all_corners:
        return None
    
    # 合并所有边界框，计算总的包围盒
    all_corners = np.concatenate(all_corners, axis=0)  # (N*8, 3)
    min_xyz = np.min(all_corners, axis=0)
    max_xyz = np.max(all_corners, axis=0)
    
    # 从场景点云中筛选属于该对象的点
    scene_points = np.asarray(scene_pcds.points)
    scene_colors = np.asarray(scene_pcds.colors)
    
    in_box_mask = np.all((scene_points >= min_xyz) & (scene_points <= max_xyz), axis=1)
    
    if not np.any(in_box_mask):
        return None
    
    # 创建对象点云
    obj_pcds = o3d.geometry.PointCloud()
    obj_pcds.points = o3d.utility.Vector3dVector(scene_points[in_box_mask])
    obj_pcds.colors = o3d.utility.Vector3dVector(scene_colors[in_box_mask])
    
    return obj_pcds

def save_point_cloud(pcds, output_path):
    """保存点云到文件"""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    success = o3d.io.write_point_cloud(output_path, pcds)
    return success

def generate_masks_for_object(obj_dir, obj_id):
    """为对象的所有时间戳生成mask"""
    info_path = os.path.join(obj_dir, "info.json")
    if not os.path.exists(info_path):
        return False
    
    with open(info_path, 'r') as f:
        info_list = json.load(f)
    
    # 加载对象点云
    pcds_path = os.path.join(obj_dir, "pcds", f"{obj_id}.ply")
    if not os.path.exists(pcds_path):
        return False
    
    pcds = o3d.io.read_point_cloud(pcds_path)
    
    wide_path = os.path.join(obj_dir, "wide")
    if not os.path.exists(wide_path):
        return False
    
    # 为每个时间戳生成mask
    for time_stamp in os.listdir(wide_path):
        generate_mask_for_timestamp(pcds, time_stamp, obj_dir, info_list)
    
    return True

def process_scene(scene_dir):
    """处理整个场景"""
    # 1. 构建场景统一点云
    scene_pcds = build_scene_point_cloud(scene_dir)
    if scene_pcds is None or len(scene_pcds.points) == 0:
        print(f"场景点云构建失败: {scene_dir}")
        return
    
    # 2. 为每个对象分割点云
    for obj_id in os.listdir(scene_dir):
        obj_dir = os.path.join(scene_dir, obj_id)
        if not os.path.isdir(obj_dir):
            continue
        
        # 从场景点云中分割对象
        obj_pcds = segment_object_from_scene(scene_pcds, obj_dir, obj_id)
        if obj_pcds is None:
            continue
        
        # 保存对象点云
        pcds_dir_path = os.path.join(obj_dir, "pcds")
        output_path = os.path.join(pcds_dir_path, f"{obj_id}.ply")
        if save_point_cloud(obj_pcds, output_path):
            print(f"保存对象点云到: {output_path}")
        
        # 生成masks
        generate_masks_for_object(obj_dir, obj_id)


# /root/public_data/CA-1M/CA-1M-ORGANIZED-WITH-OBJID
#     -scene_ids
#         -objids
#             gt
#             wide
#             info.json