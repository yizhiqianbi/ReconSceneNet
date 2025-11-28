import os
import shutil
os.environ['SPCONV_ALGO'] = 'native'
from typing import *
import torch
import numpy as np
import imageio
from easydict import EasyDict as edict
from PIL import Image
from trellis.pipelines import TrellisVGGTTo3DPipeline
from trellis.representations import Gaussian, MeshExtractResult
from trellis.utils import render_utils, postprocessing_utils
from plyfile import PlyData, PlyElement
import time
import datetime
from wheels.vggt.vggt.utils.load_fn import load_and_preprocess_images
from wheels.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
import open3d as o3d
from torchvision import transforms as TF
from PIL import Image
import sys
sys.path.append("wheels")
from wheels.mast3r.model import AsymmetricMASt3R
from wheels.mast3r.fast_nn import fast_reciprocal_NNs
from wheels.dust3r.dust3r.inference import inference
from wheels.dust3r.dust3r.utils.image import load_images_new
from trellis.utils.general_utils import *
import copy
import glob
import json
import torchvision
from tqdm import tqdm
import torch
from PIL import Image
from torchvision import transforms as TF
VGGT_dtype = torch.float32
MAX_SEED = np.iinfo(np.int32).max
device = "cuda" if torch.cuda.is_available() else "cpu"


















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


# def mask_by_nozero(image: Image.Image) -> Image.Image:
#     image = np.array(image)
#     assert image.shape[-1] == 3
#     mask = (image > 0).all(axis=-1)
#     image = Image.fromarray(mask.astype(np.uint8) * 255)
#     return image

def add_alpha_channel(image: Image.Image, mask: Union[Image.Image, np.ndarray, int]) -> Image.Image:
    image = np.array(image)
    if isinstance(mask, Image.Image):
        mask = np.array(mask)
    elif isinstance(mask, np.ndarray):
        mask = mask
    elif isinstance(mask, int):
        mask = np.zeros_like(image[..., 0]) + mask
    else:
        raise ValueError(f"Unsupported type of mask: {type(mask)}")
    image = np.concatenate([image, mask[..., None]], axis=-1)
    image = Image.fromarray(image, mode="RGBA")
    return image

def crop_image(image: Image.Image,
               mask: Union[Image.Image, np.ndarray, int],
               margin_ratio: float = 1.2) -> Image.Image:
    """
    按 mask 最小外接矩形向外多留 (margin_ratio-1)*100% 的边距再裁剪。
    margin_ratio=1.2 表示留出 20 % 的“呼吸区”。
    """
    if isinstance(mask, int):
        if mask <= 0:
            return image
        w, h = image.size
        box = (mask, mask, w - mask, h - mask)
        return image.crop(box)

    # 1. 统一转成 2D 布尔数组
    if isinstance(mask, Image.Image):
        mask_np = np.asarray(mask.convert('L')).astype(bool)
    elif isinstance(mask, np.ndarray):
        mask_np = np.asarray(mask).astype(bool)
    else:
        raise TypeError('mask 类型仅支持 PIL.Image / np.ndarray / int')

    rows = np.any(mask_np, axis=1)
    cols = np.any(mask_np, axis=0)
    if not np.any(rows) or not np.any(cols):
        return image

    y_min, y_max = np.where(rows)[0][[0, -1]]
    x_min, x_max = np.where(cols)[0][[0, -1]]

    # 2. 中心不变，宽高各放大 margin_ratio 倍
    h_half = (y_max - y_min + 1) / 2
    w_half = (x_max - x_min + 1) / 2
    cy = (y_min + y_max + 1) / 2
    cx = (x_min + x_max + 1) / 2

    h_new = h_half * margin_ratio
    w_new = w_half * margin_ratio

    y1 = int(np.round(cy - h_new))
    y2 = int(np.round(cy + h_new))
    x1 = int(np.round(cx - w_new))
    x2 = int(np.round(cx + w_new))

    # 3. 限制在图像边界内
    w_img, h_img = image.size
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w_img, x2)
    y2 = min(h_img, y2)

    return image.crop((x1, y1, x2, y2))



def make_square_bbox(bbox: Tuple[int, int, int, int], W: int, H: int) -> Tuple[int, int, int, int]:
    """
    给定一个 bbox (left, top, right, bottom) 和图像宽高 (W, H)，
    沿着短边方向扩展，使其尽量变成正方形，且不超过图像边界。
    """
    left, top, right, bottom = bbox
    bw = right - left
    bh = bottom - top

    # 如果已经是正方形
    if bw == bh:
        return bbox

    if bw < bh:
        # 横向扩展
        target_w = min(bh, W)  # 理想宽度 = 高度，不能超过图像宽度
        extra = target_w - bw
        left_new = left - extra // 2
        right_new = right + (extra - extra // 2)

        # 边界调整
        if left_new < 0:
            left_new = 0
            right_new = left_new + target_w
        if right_new > W:
            right_new = W
            left_new = right_new - target_w
        
        left, top, right, bottom = int(left_new), top, int(right_new), bottom
    else:
        # 纵向扩展
        target_h = min(bw, H)  # 理想高度 = 宽度，不能超过图像高度
        extra = target_h - bh
        top_new = top - extra // 2
        bottom_new = bottom + (extra - extra // 2)

        if top_new < 0:
            top_new = 0
            bottom_new = top_new + target_h
        if bottom_new > H:
            bottom_new = H
            top_new = bottom_new - target_h
        
        left, top, right, bottom = left, int(top_new), right, int(bottom_new)

    left = max(0, left)
    top = max(0, top)
    right = min(W, right)
    bottom = min(H, bottom)
    return left, top, right, bottom



from copy import deepcopy




# def preprocess_image(image: Image.Image) -> Image.Image:
#     """
#     Preprocess the input image for 3D generation.
    
#     This function is called when a user uploads an image or selects an example.
#     It applies background removal and other preprocessing steps necessary for
#     optimal 3D model generation.

#     Args:
#         image (Image.Image): The input image from the user

#     Returns:
#         Image.Image: The preprocessed image ready for 3D generation
#     """
#     processed_image = pipeline.preprocess_image(image)
#     return processed_image


# def preprocess_videos(video: str) -> List[Tuple[Image.Image, str]]:
#     """
#     Preprocess the input video for multi-image 3D generation.
    
#     This function is called when a user uploads a video.
#     It extracts frames from the video and processes each frame to prepare them
#     for the multi-image 3D generation pipeline.
    
#     Args:
#         video (str): The path to the input video file
        
#     Returns:
#         List[Tuple[Image.Image, str]]: The list of preprocessed images ready for 3D generation
#     """
#     vid = imageio.get_reader(video, 'ffmpeg')
#     fps = vid.get_meta_data()['fps']
#     images = []
#     for i, frame in enumerate(vid):
#         if i % max(int(fps * 1), 1) == 0:
#             img = Image.fromarray(frame)
#             W, H = img.size
#             img = img.resize((int(W / H * 512), 512))
#             images.append(img)
#     vid.close()
#     processed_images = [pipeline.preprocess_image(image) for image in images]
#     return processed_images


# def preprocess_images(images: List[Tuple[Image.Image, str]]) -> List[Image.Image]:
#     """
#     Preprocess a list of input images for multi-image 3D generation.
    
#     This function is called when users upload multiple images in the gallery.
#     It processes each image to prepare them for the multi-image 3D generation pipeline.
    
#     Args:
#         images (List[Tuple[Image.Image, str]]): The input images from the gallery
        
#     Returns:
#         List[Image.Image]: The preprocessed images ready for 3D generation
#     """
#     images = [image[0] for image in images]
#     processed_images = [pipeline.preprocess_image(image) for image in images]
#     return processed_images


def pack_state(gs: Gaussian, mesh: MeshExtractResult) -> dict:
    return {
        'gaussian': {
            **gs.init_params,
            '_xyz': gs._xyz.cpu().numpy(),
            '_features_dc': gs._features_dc.cpu().numpy(),
            '_scaling': gs._scaling.cpu().numpy(),
            '_rotation': gs._rotation.cpu().numpy(),
            '_opacity': gs._opacity.cpu().numpy(),
        },
        'mesh': {
            'vertices': mesh.vertices.cpu().numpy(),
            'faces': mesh.faces.cpu().numpy(),
        },
    }
    
    
def unpack_state(state: dict) -> Tuple[Gaussian, edict, str]:
    gs = Gaussian(
        aabb=state['gaussian']['aabb'],
        sh_degree=state['gaussian']['sh_degree'],
        mininum_kernel_size=state['gaussian']['mininum_kernel_size'],
        scaling_bias=state['gaussian']['scaling_bias'],
        opacity_bias=state['gaussian']['opacity_bias'],
        scaling_activation=state['gaussian']['scaling_activation'],
    )
    gs._xyz = torch.tensor(state['gaussian']['_xyz'], device='cuda')
    gs._features_dc = torch.tensor(state['gaussian']['_features_dc'], device='cuda')
    gs._scaling = torch.tensor(state['gaussian']['_scaling'], device='cuda')
    gs._rotation = torch.tensor(state['gaussian']['_rotation'], device='cuda')
    gs._opacity = torch.tensor(state['gaussian']['_opacity'], device='cuda')
    
    mesh = edict(
        vertices=torch.tensor(state['mesh']['vertices'], device='cuda'),
        faces=torch.tensor(state['mesh']['faces'], device='cuda'),
    )
    
    return gs, mesh


def get_seed(randomize_seed: bool, seed: int) -> int:
    """
    Get the random seed for generation.
    
    This function is called by the generate button to determine whether to use
    a random seed or the user-specified seed value.
    
    Args:
        randomize_seed (bool): Whether to generate a random seed
        seed (int): The user-specified seed value
        
    Returns:
        int: The seed to use for generation
    """
    return np.random.randint(0, MAX_SEED) if randomize_seed else seed

def align_camera(num_frames, extrinsic, intrinsic, rend_extrinsics, rend_intrinsics):

    extrinsic_tmp = extrinsic.clone()
    camera_relative = torch.matmul(extrinsic_tmp[:num_frames,:3,:3].permute(0,2,1), extrinsic_tmp[num_frames:,:3,:3])
    camera_relative_angle = torch.acos(((camera_relative[:,0,0] + camera_relative[:,1,1] + camera_relative[:,2,2] - 1) / 2).clamp(-1, 1))
    idx = torch.argmin(camera_relative_angle)
    target_extrinsic = rend_extrinsics[idx:idx+1].clone()

    focal_x = intrinsic[:num_frames,0,0].mean()
    focal_y = intrinsic[:num_frames,1,1].mean()
    focal = (focal_x + focal_y) / 2
    rend_focal = (rend_intrinsics[0][0,0] + rend_intrinsics[0][1,1]) * 518 / 2
    focal_scale = rend_focal / focal
    target_intrinsic = intrinsic[num_frames:].clone()
    fxy = (target_intrinsic[:,0,0] + target_intrinsic[:,1,1]) / 2 * focal_scale 
    target_intrinsic[:,0,0] = fxy
    target_intrinsic[:,1,1] = fxy
    return target_extrinsic, target_intrinsic



def refine_pose_mast3r(rend_image_pil, target_image_pil, original_size, fxy, target_extrinsic, rend_depth):
    images_mast3r = load_images_new([rend_image_pil, target_image_pil], size=512, square_ok=True)
    with torch.no_grad():
        output = inference([tuple(images_mast3r)], mast3r_model, device, batch_size=1, verbose=False)
    view1, pred1 = output['view1'], output['pred1']
    view2, pred2 = output['view2'], output['pred2']
    del output
    desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

    # find 2D-2D matches between the two images
    matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8,
                                                device=device, dist='dot', block_size=2**13)

    # ignore small border around the edge
    H0, W0 = view1['true_shape'][0]
    
    valid_matches_im0 = (matches_im0[:, 0] >= 3) & (matches_im0[:, 0] < int(W0) - 3) & (
        matches_im0[:, 1] >= 3) & (matches_im0[:, 1] < int(H0) - 3)

    H1, W1 = view2['true_shape'][0]
    valid_matches_im1 = (matches_im1[:, 0] >= 3) & (matches_im1[:, 0] < int(W1) - 3) & (
        matches_im1[:, 1] >= 3) & (matches_im1[:, 1] < int(H1) - 3)

    valid_matches = valid_matches_im0 & valid_matches_im1
    matches_im0, matches_im1 = matches_im0[valid_matches], matches_im1[valid_matches]
    scale_x = original_size[1] / W0.item()
    scale_y = original_size[0] / H0.item()
    for pixel in matches_im1:
        pixel[0] *= scale_x
        pixel[1] *= scale_y
    for pixel in matches_im0:
        pixel[0] *= scale_x
        pixel[1] *= scale_y
    depth_map = rend_depth[0]
    fx, fy, cx, cy = fxy.item(), fxy.item(), original_size[1]/2, original_size[0]/2  # Example values for focal lengths and principal point
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    dist_eff = np.array([0,0,0,0], dtype=np.float32)
    predict_c2w_ini = np.linalg.inv(target_extrinsic[0].cpu().numpy())
    predict_w2c_ini = target_extrinsic[0].cpu().numpy()
    initial_rvec, _ = cv2.Rodrigues(predict_c2w_ini[:3,:3].astype(np.float32))
    initial_tvec = predict_c2w_ini[:3,3].astype(np.float32)
    K_inv = np.linalg.inv(K)
    height, width = depth_map.shape
    x_coords, y_coords = np.meshgrid(np.arange(width), np.arange(height))
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    depth_flat = depth_map.flatten()
    x_normalized = (x_flat - K[0, 2]) / K[0, 0]
    y_normalized = (y_flat - K[1, 2]) / K[1, 1]
    X_camera = depth_flat * x_normalized
    Y_camera = depth_flat * y_normalized
    Z_camera = depth_flat
    points_camera = np.vstack((X_camera, Y_camera, Z_camera, np.ones_like(X_camera)))
    points_world = predict_c2w_ini @ points_camera
    X_world = points_world[0, :]
    Y_world = points_world[1, :]
    Z_world = points_world[2, :]
    points_3D = np.vstack((X_world, Y_world, Z_world))
    scene_coordinates_gs = points_3D.reshape(3, original_size[0], original_size[1])
    points_3D_at_pixels = np.zeros((matches_im0.shape[0], 3))
    for i, (x, y) in enumerate(matches_im0):
        points_3D_at_pixels[i] = scene_coordinates_gs[:, y, x]

    success, rvec, tvec, inliers = cv2.solvePnPRansac(points_3D_at_pixels.astype(np.float32), matches_im1.astype(np.float32), K, \
                                                      dist_eff,rvec=initial_rvec,tvec=initial_tvec, useExtrinsicGuess=True, reprojectionError=1.0,\
                                                      iterationsCount=2000,flags=cv2.SOLVEPNP_EPNP)
    R = perform_rodrigues_transformation(rvec)
    trans = -R.T @ np.matrix(tvec)
    predict_c2w_refine = np.eye(4)
    predict_c2w_refine[:3,:3] = R.T
    predict_c2w_refine[:3,3] = trans.reshape(3)
    target_extrinsic_final = torch.tensor(predict_c2w_refine).inverse().cuda()[None].float()
    return target_extrinsic_final, matches_im0, matches_im1

def pointcloud_registration(rend_image_pil, target_image_pil, original_size, fxy, target_extrinsic, rend_depth, target_pointmap):
    images_mast3r = load_images_new([rend_image_pil, target_image_pil], size=512, square_ok=True)
    with torch.no_grad():
        output = inference([tuple(images_mast3r)], mast3r_model, device, batch_size=1, verbose=False)
    view1, pred1 = output['view1'], output['pred1']
    view2, pred2 = output['view2'], output['pred2']
    del output
    desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

    # find 2D-2D matches between the two images
    matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8,
                                                device=device, dist='dot', block_size=2**13)
    
    # ignore small border around the edge
    H0, W0 = view1['true_shape'][0]
    
    valid_matches_im0 = (matches_im0[:, 0] >= 3) & (matches_im0[:, 0] < int(W0) - 3) & (
        matches_im0[:, 1] >= 3) & (matches_im0[:, 1] < int(H0) - 3)

    H1, W1 = view2['true_shape'][0]
    valid_matches_im1 = (matches_im1[:, 0] >= 3) & (matches_im1[:, 0] < int(W1) - 3) & (
        matches_im1[:, 1] >= 3) & (matches_im1[:, 1] < int(H1) - 3)

    valid_matches = valid_matches_im0 & valid_matches_im1
    matches_im0, matches_im1 = matches_im0[valid_matches], matches_im1[valid_matches]
    scale_x = original_size[1] / W0.item()
    scale_y = original_size[0] / H0.item()
    for pixel in matches_im1:
        pixel[0] *= scale_x
        pixel[1] *= scale_y
    for pixel in matches_im0:
        pixel[0] *= scale_x
        pixel[1] *= scale_y
    depth_map = rend_depth[0]
    fx, fy, cx, cy = fxy.item(), fxy.item(), original_size[1]/2, original_size[0]/2  # Example values for focal lengths and principal point
    K = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0, 0, 1]
    ])
    dist_eff = np.array([0,0,0,0], dtype=np.float32)
    predict_c2w_ini = np.linalg.inv(target_extrinsic[0].cpu().numpy())
    predict_w2c_ini = target_extrinsic[0].cpu().numpy()
    initial_rvec, _ = cv2.Rodrigues(predict_c2w_ini[:3,:3].astype(np.float32))
    initial_tvec = predict_c2w_ini[:3,3].astype(np.float32)
    K_inv = np.linalg.inv(K)
    height, width = depth_map.shape
    x_coords, y_coords = np.meshgrid(np.arange(width), np.arange(height))
    x_flat = x_coords.flatten()
    y_flat = y_coords.flatten()
    depth_flat = depth_map.flatten()
    x_normalized = (x_flat - K[0, 2]) / K[0, 0]
    y_normalized = (y_flat - K[1, 2]) / K[1, 1]
    X_camera = depth_flat * x_normalized
    Y_camera = depth_flat * y_normalized
    Z_camera = depth_flat
    points_camera = np.vstack((X_camera, Y_camera, Z_camera, np.ones_like(X_camera)))
    points_world = predict_c2w_ini @ points_camera
    X_world = points_world[0, :]
    Y_world = points_world[1, :]
    Z_world = points_world[2, :]
    points_3D = np.vstack((X_world, Y_world, Z_world))
    scene_coordinates_gs = points_3D.reshape(3, original_size[0], original_size[1])
    points_3D_at_pixels = np.zeros((matches_im0.shape[0], 3))
    for i, (x, y) in enumerate(matches_im0):
        points_3D_at_pixels[i] = scene_coordinates_gs[:, y, x]
    
    points_3D_at_pixels_2 = np.zeros((matches_im1.shape[0], 3))
    for i, (x, y) in enumerate(matches_im1):
        points_3D_at_pixels_2[i] = target_pointmap[:, y, x]

    dist_1 = np.linalg.norm(points_3D_at_pixels - points_3D_at_pixels.mean(axis=0), axis=1)
    scale_1 = dist_1[dist_1 < np.percentile(dist_1, 99)].mean()
    dist_2 = np.linalg.norm(points_3D_at_pixels_2 - points_3D_at_pixels_2.mean(axis=0), axis=1)
    scale_2 = dist_2[dist_2 < np.percentile(dist_2, 99)].mean()
    # scale_1 = np.linalg.norm(points_3D_at_pixels - points_3D_at_pixels.mean(axis=0), axis=1).mean()
    # scale_2 = np.linalg.norm(points_3D_at_pixels_2 - points_3D_at_pixels_2.mean(axis=0), axis=1).mean()
    points_3D_at_pixels_2 = points_3D_at_pixels_2 * (scale_1 / scale_2)
    pcd_1 = o3d.geometry.PointCloud()
    pcd_1.points = o3d.utility.Vector3dVector(points_3D_at_pixels)
    pcd_2 = o3d.geometry.PointCloud()
    pcd_2.points = o3d.utility.Vector3dVector(points_3D_at_pixels_2)
    indices = np.arange(points_3D_at_pixels.shape[0])
    correspondences = np.stack([indices, indices], axis=1)
    correspondences = o3d.utility.Vector2iVector(correspondences)
    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
        pcd_2,
        pcd_1,
        correspondences,
        0.03,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=5,
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(10000, 10000),
    )
    transformation_matrix = result.transformation.copy()
    transformation_matrix[:3,:3] = transformation_matrix[:3,:3] * (scale_1 / scale_2)
    return transformation_matrix, result.fitness

import utils3d
def _voxelize(mesh_path, rot):
    mesh = o3d.io.read_triangle_mesh(mesh_path)
    # clamp vertices to the range [-0.5, 0.5]
    vertices = np.clip(np.asarray(mesh.vertices), -0.5 + 1e-6, 0.5 - 1e-6)
    vertices = vertices @ rot
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    voxel_grid = o3d.geometry.VoxelGrid.create_from_triangle_mesh_within_bounds(mesh, voxel_size=1/64, min_bound=(-0.5, -0.5, -0.5), max_bound=(0.5, 0.5, 0.5))
    vertices = np.array([voxel.grid_index for voxel in voxel_grid.get_voxels()])
    assert np.all(vertices >= 0) and np.all(vertices < 64), "Some vertices are out of bounds"
    vertices = (vertices + 0.5) / 64 - 0.5
    return vertices




def get_vggt_world_points(images, alphas):
    # ============================= VGGT估计姿态和深度图 =====================================
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=pipeline.VGGT_dtype):
            images = images[None]
            aggregated_tokens_list, ps_idx = pipeline.VGGT_model.aggregator(images)
        # Predict Cameras
        pose_enc = pipeline.VGGT_model.camera_head(aggregated_tokens_list)[-1]
        # Extrinsic and intrinsic matrices, following OpenCV convention (camera from world)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        # Predict Point Cloud
        point_map, point_conf = pipeline.VGGT_model.point_head(aggregated_tokens_list, images, ps_idx)
        del aggregated_tokens_list
        
    # ======================= VGGT 透明度, 置信度, 球, 过滤外点, 归一化 ================================
        mask = (alphas[:,0,...][...,None] > 0.8)
        conf_threshold = np.percentile(point_conf.cpu().numpy(), 50)
        confidence_mask = (point_conf[0] > conf_threshold) & (point_conf[0] > 1e-5)
        mask = mask & confidence_mask[...,None]
        point_map_by_unprojection = point_map[0]
        point_map_clean = point_map_by_unprojection[mask[...,0]]
        center_point = point_map_clean.mean(0)
        scale = np.percentile((point_map_clean - center_point[None]).norm(dim=-1).cpu().numpy(), 98)
        outlier_mask = (point_map_by_unprojection - center_point[None]).norm(dim=-1) <= scale
        final_mask = mask & outlier_mask[...,None]
        point_map_perframe = (point_map_by_unprojection - center_point[None, None, None]) / (2 * scale)
        point_map_perframe[~final_mask[...,0]] = 127/255
        point_map_perframe = point_map_perframe.permute(0,3,1,2)
        images = images[0].permute(0,2,3,1)
        images[~(alphas[:,0,...][...,None] > 0.8)[...,0]] = 0.
        
    # ============================= VGGT 按照球过滤外点 =====================================
        vggt_extrinsic = extrinsic[0]
        vggt_extrinsic = torch.cat([vggt_extrinsic, torch.tensor([[[0,0,0,1]]]).repeat(vggt_extrinsic.shape[0], 1, 1).to(vggt_extrinsic)], dim=1)
        vggt_intrinsic = intrinsic[0]
        vggt_intrinsic[:,:2] = vggt_intrinsic[:,:2] / 518
        vggt_extrinsic[:,:3,3] = (torch.matmul(vggt_extrinsic[:,:3,:3], center_point[None,:,None].float())[...,0] + vggt_extrinsic[:,:3,3]) / (2 * scale)
        
        # VGGT 内参 + 外参 + 点云
        pointcloud = point_map_perframe.permute(0,2,3,1)[final_mask[...,0]]
        idxs = torch.randperm(pointcloud.shape[0])[:min(50000, pointcloud.shape[0])]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud[idxs].cpu().numpy())
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=3.0)
        inlier_cloud = pcd.select_by_index(ind)
        outlier_cloud = pcd.select_by_index(ind, invert=True)
    
    voxel_size = 1/64
    down_pcd = inlier_cloud.voxel_down_sample(voxel_size)
    torch.cuda.empty_cache()
    return down_pcd, point_map_perframe
    
    
import numpy as np
import random
from PIL import Image, ImageDraw, ImageFont

def visualize_matches(
    img1_pil: Image.Image,
    img2_pil: Image.Image,
    matches_im0: np.ndarray,
    matches_im1: np.ndarray,
    save_path: str,
    max_num_samples: int = 300
):
    """
    可视化两张图像之间的匹配点。
    
    Args:
        img1_pil (PIL.Image): 左图（如渲染图）
        img2_pil (PIL.Image): 右图（如目标输入图）
        matches_im0 (np.ndarray): 左图上的匹配点 (N, 2)
        matches_im1 (np.ndarray): 右图上的匹配点 (N, 2)
        save_path (str): 保存路径
        max_num_samples (int): 最大显示的匹配数
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # 转 numpy
    img1 = np.array(img1_pil.convert("RGB")).copy()
    img2 = np.array(img2_pil.convert("RGB")).copy()

    # 拼接两张图像（左右拼）
    h = max(img1.shape[0], img2.shape[0])
    w = img1.shape[1] + img2.shape[1]
    canvas = Image.new("RGB", (w, h), (0, 0, 0))
    canvas.paste(Image.fromarray(img1), (0, 0))
    canvas.paste(Image.fromarray(img2), (img1.shape[1], 0))
    draw = ImageDraw.Draw(canvas)

    # 采样匹配点
    total_matches = matches_im0.shape[0]
    if total_matches > max_num_samples:
        idx = random.sample(range(total_matches), max_num_samples)
        matches_im0 = matches_im0[idx]
        matches_im1 = matches_im1[idx]

    # 绘制匹配线
    offset = img1.shape[1]
    for (x0, y0), (x1, y1) in zip(matches_im0, matches_im1):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        draw.line([(x0, y0), (x1 + offset, y1)], fill=color, width=1)
        r = 2
        draw.ellipse([(x0 - r, y0 - r), (x0 + r, y0 + r)], fill=color)
        draw.ellipse([(x1 + offset - r, y1 - r), (x1 + offset + r, y1 + r)], fill=color)

    # 添加文字：匹配总数
    text = f"Total matches: {total_matches} (showing {min(total_matches, max_num_samples)})"
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except:
        font = ImageFont.load_default()
    draw.text((10, 10), text, fill=(255, 255, 0), font=font)

    # 保存图像
    canvas.save(save_path)
    print(f"[✓] Match visualization saved to: {save_path}")
    
    
    

def rgb_to_rgba_with_mask(image: Image.Image, use_mask: bool = True) -> Image.Image:
    """
    将一张 RGB Image 转换为 RGBA Image。
    Alpha 通道由 (x > 0).any() 生成 —— 即任意通道大于0的像素为不透明。

    参数:
        image: PIL.Image 对象，必须为 RGB 模式

    返回:
        带有 alpha 通道的 RGBA 图像 (PIL.Image)
    """
    # 确保是 RGB 格式
    if image.mode != "RGB":
        image = image.convert("RGB")

    # 转换为 numpy 数组
    arr = np.array(image)

    # 根据 (x > 0).any(axis=-1) 生成 mask
    mask = (arr > 0).any(axis=-1).astype(np.uint8) * 255  # 0 或 255
    
    # 拼接 alpha 通道
    if use_mask:
        rgba = np.dstack([arr, mask])
    else:
        rgba = np.dstack([arr, np.full_like(arr[..., 0], 255)])
    

    # 转回 PIL Image
    return Image.fromarray(rgba, mode="RGBA"), mask


def add_mask_to_depth(depth: Image.Image, mask: np.ndarray) -> Image.Image:
    """
    根据给定的 mask 将深度图中 mask 外的区域置为 0。

    参数:
        depth: PIL.Image 对象（灰度图 L 模式）
        mask: numpy.ndarray，0-255 的二值 mask，形状与 depth 一致

    返回:
        处理后的深度图（PIL.Image）
    """
    # 确保深度图是灰度模式
    # assert depth.mode == "L", f"depth.mode: {depth.mode}"

    # 转 numpy 数组
    depth_arr = np.array(depth)

    # 确保 mask 是 0/1 形式（布尔）
    mask_bool = mask > 0

    # 应用 mask —— mask 外的部分清零
    depth_masked = depth_arr * mask_bool

    # 转回 PIL Image
    return Image.fromarray(depth_masked)

def render_multiview(sample, resolution=518, ssaa=4, bg_color=(0, 0, 0), num_frames=30, r = 2, fov = 40, random_offset=False, only_color=False, **kwargs):
    if random_offset:
        yaws = []
        pitchs = []
        offset = (np.random.rand(), np.random.rand())
        for i in range(num_frames):
            y, p = render_utils.sphere_hammersley_sequence(i, num_frames, offset)
            yaws.append(y)
            pitchs.append(p)
    else:
        cams = [render_utils.sphere_hammersley_sequence(i, num_frames) for i in range(num_frames)]
        yaws = [cam[0] for cam in cams]
        pitchs = [cam[1] for cam in cams]
    extrinsics, intrinsics = render_utils.yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, r, fov)
    res = render_utils.render_frames(sample, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': bg_color, 'ssaa': ssaa}, **kwargs)
    return res['color'] if only_color else res, extrinsics, intrinsics


def unproject(depth, K, RT, max_depth=10.0):
    """ from hb """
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





# def load_and_preprocess_images_v2(image_path_list):
#     """
#     A quick start function to load and preprocess images for model input.
#     This assumes the images should have the same shape for easier batching, but our model can also work well with different shapes.

#     Args:
#         image_path_list (list): List of paths to image files

#     Returns:
#         torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, H, W)

#     Raises:
#         ValueError: If the input list is empty

#     Notes:
#         - Images with different dimensions will be padded with white (value=1.0)
#         - A warning is printed when images have different shapes
#         - The function ensures width=518px while maintaining aspect ratio
#         - Height is adjusted to be divisible by 14 for compatibility with model requirements
#     """
#     # Check for empty list
#     if len(image_path_list) == 0:
#         raise ValueError("At least 1 image is required")

#     images = []
#     alphas = []
#     shapes = set()
#     to_tensor = TF.ToTensor()

#     # First process all images and collect their shapes
#     # for image_path in image_path_list:
#     mode = image_path_list[0][0].mode
#     for img in image_path_list:

#         # Open image
#         # img = Image.open(image_path)
#         img = img[0]

#         # If there's an alpha channel, blend onto white background:
#         # if img.mode == "RGBA":
#         assert img.mode == mode, f"img.mode: {img.mode}, mode: {mode}"
#         if mode == "RGBA":
#             # Create white background
#             alphas.append(to_tensor(img)[3:])
#             # background = Image.new("RGBA", img.size, (255, 255, 255, 255))
#             # Alpha composite onto the white background
#             # img = Image.alpha_composite(background, img)


#         # Now convert to "RGB" (this step assigns white for transparent areas)
#         img = img.convert("RGB")

#         width, height = img.size
#         new_width = 518

#         # Calculate height maintaining aspect ratio, divisible by 14
#         new_height = round(height * (new_width / width) / 14) * 14

#         # Resize with new dimensions (width, height)

#         img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
#         img = to_tensor(img)  # Convert to tensor (0, 1)

#         # Center crop height if it's larger than 518
#         if new_height < 518:
#             raise Exception(f"new_height: {new_height}, height: {height}")
        
#         if new_height > 518:
#             raise Exception(f"new_height: {new_height}, height: {height}")
#             start_y = (new_height - 518) // 2
#             img = img[:, start_y : start_y + 518, :]

#         shapes.add((img.shape[1], img.shape[2]))
#         images.append(img)

#     # Check if we have different shapes
#     # In theory our model can also work well with different shapes

#     if len(shapes) > 1:
#         print(f"Warning: Found images with different shapes: {shapes}")
#         raise ValueError("Found images with different shapes")
#         # # Find maximum dimensions
#         # max_height = max(shape[0] for shape in shapes)
#         # max_width = max(shape[1] for shape in shapes)

#         # # Pad images if necessary
#         # padded_images = []
#         # for img in images:
#         #     h_padding = max_height - img.shape[1]
#         #     w_padding = max_width - img.shape[2]

#         #     if h_padding > 0 or w_padding > 0:
#         #         pad_top = h_padding // 2
#         #         pad_bottom = h_padding - pad_top
#         #         pad_left = w_padding // 2
#         #         pad_right = w_padding - pad_left

#         #         img = torch.nn.functional.pad(
#         #             img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
#         #         )
#         #     padded_images.append(img)
#         # images = padded_images

#     images = torch.stack(images)  # concatenate images
#     alphas = torch.stack(alphas)  # concatenate images

#     # Ensure correct shape when single image
#     if len(image_path_list) == 1:
#         # Verify shape is (1, C, H, W)
#         if images.dim() == 3:
#             images = images.unsqueeze(0)
#             alphas = alphas.unsqueeze(0)

#     N, C, H, W = images.shape
#     assert images.shape == (N, C, H, W), f"images.shape: {images.shape}"
#     assert alphas.shape == (N, 1, H, W), f"alphas.shape: {alphas.shape}"
#     return images, alphas


def depth_to_cam_coords_points(depth_map: np.ndarray, intrinsic: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert a depth map to camera coordinates.

    Args:
        depth_map (np.ndarray): Depth map of shape (H, W).
        intrinsic (np.ndarray): Camera intrinsic matrix of shape (3, 3).

    Returns:
        tuple[np.ndarray, np.ndarray]: Camera coordinates (H, W, 3)
    """
    H, W = depth_map.shape
    assert intrinsic.shape == (3, 3), "Intrinsic matrix must be 3x3"
    assert intrinsic[0, 1] == 0 and intrinsic[1, 0] == 0, "Intrinsic matrix must have zero skew"

    # Intrinsic parameters
    fu, fv = intrinsic[0, 0], intrinsic[1, 1]
    cu, cv = intrinsic[0, 2], intrinsic[1, 2]

    # Generate grid of pixel coordinates
    u, v = np.meshgrid(np.arange(W), np.arange(H))

    # Unproject to camera coordinates
    x_cam = (u - cu) * depth_map / fu
    y_cam = (v - cv) * depth_map / fv
    z_cam = depth_map

    # Stack to form camera coordinates
    cam_coords = np.stack((x_cam, y_cam, z_cam), axis=-1).astype(np.float32)

    return cam_coords



def depth_to_world_coords_points(
    depth_map: np.ndarray,
    extrinsic: np.ndarray,
    intrinsic: np.ndarray,
    eps=1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convert a depth map to world coordinates.

    Args:
        depth_map (np.ndarray): Depth map of shape (H, W).
        intrinsic (np.ndarray): Camera intrinsic matrix of shape (3, 3).
        extrinsic (np.ndarray): Camera extrinsic matrix of shape (3, 4). OpenCV camera coordinate convention, cam from world.

    Returns:
        tuple[np.ndarray, np.ndarray]: World coordinates (H, W, 3) and valid depth mask (H, W).
    """
    if depth_map is None:
        return None, None, None

    # Valid depth mask
    point_mask = depth_map > eps

    # Convert depth map to camera coordinates
    cam_coords_points = depth_to_cam_coords_points(depth_map, intrinsic)

    # Multiply with the inverse of extrinsic matrix to transform to world coordinates
    # extrinsic_inv is 4x4 (note closed_form_inverse_OpenCV is batched, the output is (N, 4, 4))
    cam_to_world_extrinsic = closed_form_inverse_se3(extrinsic[None])[0]

    R_cam_to_world = cam_to_world_extrinsic[:3, :3]
    t_cam_to_world = cam_to_world_extrinsic[:3, 3]

    # Apply the rotation and translation to the camera coordinates
    world_coords_points = np.dot(cam_coords_points, R_cam_to_world.T) + t_cam_to_world  # HxWx3, 3x3 -> HxWx3
    # world_coords_points = np.einsum("ij,hwj->hwi", R_cam_to_world, cam_coords_points) + t_cam_to_world

    return world_coords_points, cam_coords_points, point_mask









def closed_form_inverse_se3(se3, R=None, T=None):
    """
    Compute the inverse of each 4x4 (or 3x4) SE3 matrix in a batch.

    If `R` and `T` are provided, they must correspond to the rotation and translation
    components of `se3`. Otherwise, they will be extracted from `se3`.

    Args:
        se3: Nx4x4 or Nx3x4 array or tensor of SE3 matrices.
        R (optional): Nx3x3 array or tensor of rotation matrices.
        T (optional): Nx3x1 array or tensor of translation vectors.

    Returns:
        Inverted SE3 matrices with the same type and device as `se3`.

    Shapes:
        se3: (N, 4, 4)
        R: (N, 3, 3)
        T: (N, 3, 1)
    """
    # Check if se3 is a numpy array or a torch tensor
    is_numpy = isinstance(se3, np.ndarray)

    # Validate shapes
    if se3.shape[-2:] != (4, 4) and se3.shape[-2:] != (3, 4):
        raise ValueError(f"se3 must be of shape (N,4,4), got {se3.shape}.")

    # Extract R and T if not provided
    if R is None:
        R = se3[:, :3, :3]  # (N,3,3)
    if T is None:
        T = se3[:, :3, 3:]  # (N,3,1)

    # Transpose R
    if is_numpy:
        # Compute the transpose of the rotation for NumPy
        R_transposed = np.transpose(R, (0, 2, 1))
        # -R^T t for NumPy
        top_right = -np.matmul(R_transposed, T)
        inverted_matrix = np.tile(np.eye(4), (len(R), 1, 1))
    else:
        R_transposed = R.transpose(1, 2)  # (N,3,3)
        top_right = -torch.bmm(R_transposed, T)  # (N,3,1)
        inverted_matrix = torch.eye(4, 4)[None].repeat(len(R), 1, 1)
        inverted_matrix = inverted_matrix.to(R.dtype).to(R.device)

    inverted_matrix[:, :3, :3] = R_transposed
    inverted_matrix[:, :3, 3:] = top_right

    return inverted_matrix



class ResizePasteCrop:
    def __init__(self, long_edge, paste_value=0, debug_root=None, scale_ratio=1.1):
        self.long_edge = long_edge
        self.paste_value = paste_value
        self.debug_root = debug_root
        self.scale_ratio = scale_ratio
        
    def _resize(self, img):
        long_edge = self.long_edge
        _w, _h = img.size
        if _w > _h:
            _new_w, _new_h = long_edge, int(_h * long_edge / _w)
        else:
            _new_w, _new_h = int(_w * long_edge / _h), long_edge
            
            
        if isinstance(img, Image.Image):
            return img.resize((_new_w, _new_h), Image.Resampling.NEAREST)
        elif isinstance(img, torch.Tensor):
            return TF.Resize((_new_w, _new_h), Image.Resampling.NEAREST)(img)
        else:
            raise ValueError(f"Invalid img type: {type(img)}")
        
    def _paste(self, img):
        _w2, _h2 = img.size
        img_pad = Image.new(img.mode, (self.long_edge, self.long_edge), self.paste_value)
        if _w2 < self.long_edge:
            pad_start_x = (self.long_edge - _w2) // 2
            pad_start_y = 0
        elif _h2 < self.long_edge:
            pad_start_y = (self.long_edge - _h2) // 2
            pad_start_x = 0
        elif _w2 == self.long_edge and _h2 == self.long_edge:
            pad_start_x = 0
            pad_start_y = 0
        else:
            raise ValueError(f"img.size: {img.size}, long_edge: {self.long_edge}")
        img_pad.paste(img, (pad_start_x, pad_start_y))
        return img_pad
    
    def _crop(self, img, mask):
        bbox = np.argwhere(mask > 127)
        bbox = np.min(bbox[:, 1]), np.min(bbox[:, 0]), np.max(bbox[:, 1]), np.max(bbox[:, 0])
        # 扩大1.1
        center = [(bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2]
        size = [bbox[2] - bbox[0], bbox[3] - bbox[1]]
        size = [x * self.scale_ratio for x in size]
        bbox = [center[0] - size[0] / 2, center[1] - size[1] / 2, center[0] + size[0] / 2, center[1] + size[1] / 2]
        bbox = [int(x) for x in bbox]
        bbox = make_square_bbox(bbox, img.width, img.height)
        return img.crop(bbox)
        
    
    
    def __call__(self, img, mask=None, debug_i=None):
        if mask is None:
            return self._paste(self._resize(img))
        else:

            ori_img = img.copy()
            img = self._crop(img, mask)
            img = self._resize(img)
            img = self._paste(img)
            
            if debug_i is not None:
                if self.debug_root is not None:
                    os.makedirs(self.debug_root, exist_ok=True)
                    cv2.imwrite(f"{self.debug_root}/I{debug_i}_mask.png", np.array(mask))
                    cv2.imwrite(f"{self.debug_root}/I{debug_i}_img.png", np.array(ori_img))
                    cv2.imwrite(f"{self.debug_root}/I{debug_i}_img_crop.png", np.array(img))
                    cv2.imwrite(f"{self.debug_root}/I{debug_i}_img_resize.png", np.array(img))
                    cv2.imwrite(f"{self.debug_root}/I{debug_i}_img_paste.png", np.array(img))
            return img
    
def points_to_depth_map(uvd, _height, _width, device='cpu'):
    """
    将 (u, v, d) 点云投影为深度图
    uvd: (N, 3), [u_pixel, v_pixel, depth]
    """
    img_h, img_w = _height, _width
    u = uvd[:, 0].round().long()
    v = uvd[:, 1].round().long()
    d = uvd[:, 2]

    # 过滤有效点
    valid = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h) & (d > 0)
    u, v, d = u[valid], v[valid], d[valid]

    if len(u) == 0:
        return torch.zeros(img_h, img_w, device=device)

    # 初始化深度图（inf 表示无点）
    depth_map = torch.full((img_h, img_w), float('inf'), device=device)

    # 直接赋值（后面用 min 处理冲突）
    # depth_map[v, u] = d

    # 可选：多个点投影到同一像素，取最近的
    # 这里用 scatter_min 更高效
    depth_np = depth_map.cpu().numpy()
    v_np = v.cpu().numpy()
    u_np = u.cpu().numpy()
    d_np = d.cpu().numpy()
    np.minimum.at(depth_np, (v_np, u_np), d_np)

    # 将 inf 设为 0（或保持 inf）
    depth_map = torch.from_numpy(depth_np).to(device)
    depth_map[depth_map == float('inf')] = 0

    return depth_map

def align_by_transform(
    down_pcd, # 世界坐标系的点云GT
    pcd, # coords_n 也就是生成的mesh对应的点云
    target_transform: np.ndarray,
    save_dir = None,
    prefix = "",
):
    # =================== 按照 target_transform 做变换 ==============================
    down_pcd_align = copy.deepcopy(down_pcd).transform(target_transform)
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        o3d.io.write_point_cloud(f"{save_dir}/{prefix}_align__down_pcd_align.ply", down_pcd_align)
    
    reg_p2p = o3d.pipelines.registration.registration_icp(
        down_pcd_align, pcd, 0.01, np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration = 10000))
    down_pcd_align_2 = copy.deepcopy(down_pcd_align).transform(reg_p2p.transformation)
    # input_points = torch.tensor(np.asarray(down_pcd_align_2.points)).to(extrinsic.device).float()
    # input_points = ((input_points + 0.5).clip(0, 1) * 63).to(torch.int32)
    if save_dir is not None:
        o3d.io.write_point_cloud(f"{save_dir}/{prefix}_align__down_pcd_align_2.ply", down_pcd_align_2)
    torch.cuda.empty_cache()
    return reg_p2p.transformation

from scipy.spatial import cKDTree
def coarse_align_by_ransac_y_only(
    source_points: np.ndarray,
    target_points: np.ndarray,
    num_trials: int = 500,
    max_rotation_deg: float = 180,
):
    """
    使用简化 RANSAC 粗对齐点云，仅拟合绕 Y 轴旋转（无平移）。

    参数:
        source_points (np.ndarray): (N, 3) 的源点云
        target_points (np.ndarray): (M, 3) 的目标点云
        num_trials (int): RANSAC 采样次数
        max_rotation_deg (float): 限制最大旋转角（默认±180度）

    返回:
        t: 函数，接受一个 (P, 3) 点云，返回旋转后的点云
        theta: 最佳估计的旋转角度（弧度）
        error: 匹配误差
    """
    start_time = time.time()
    assert source_points.ndim == 2 and source_points.shape[1] == 3
    assert target_points.ndim == 2 and target_points.shape[1] == 3

    best_theta = 0
    best_error = float("inf")
    target_kd = cKDTree(target_points)

    max_rad = np.deg2rad(max_rotation_deg)

    for _ in tqdm(range(num_trials), desc="coarse_align_by_ransac_y_only"):
        idx_src = np.random.randint(0, len(source_points))
        p = source_points[idx_src]

        idx_tgt = np.random.randint(0, len(target_points))
        q = target_points[idx_tgt]

        # 计算绕 Y 轴角度（XZ 投影）
        angle_p = np.arctan2(p[2], p[0])
        angle_q = np.arctan2(q[2], q[0])
        theta = angle_q - angle_p

        # 限制角度范围
        if abs(theta) > max_rad:
            continue

        # 旋转整个源点云
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        R = np.array([
            [cos_t, 0, sin_t],
            [0,     1,    0],
            [-sin_t, 0, cos_t]
        ])
        rotated = (R @ source_points.T).T

        # 计算平均最近邻距离作为误差
        dists, _ = target_kd.query(rotated)
        mean_error = np.mean(dists)

        if mean_error < best_error:
            best_error = mean_error
            best_theta = theta

    # 构造最终旋转矩阵
    # best_theta = 0
    cos_t, sin_t = np.cos(best_theta), np.sin(best_theta)
    R_final = np.array([
        [cos_t, 0, sin_t],
        [0,     1,    0],
        [-sin_t, 0, cos_t]
    ])

    def t(points: np.ndarray) -> np.ndarray:
        dtype = points.dtype
        assert points.shape[1] == 3
        res = (R_final @ points.T).T
        return res.astype(dtype)

    end_time = time.time()
    print(f"RANSAC 粗对齐耗时: {end_time - start_time} 秒")

    return t # , best_theta, best_error

def align_by_z_axis_rot(
    _mesh_inp_points,
    _mesh_out_points, 
    num_trials=1000,
    _len = 10000,
):
    """
    变换out, 使得out和inp一致
    """
    _mesh_inp_points = _mesh_inp_points.copy()
    _mesh_out_points = _mesh_out_points.copy()
    
    _mesh_inp_points = _mesh_inp_points[:, [0, 2, 1]]
    _mesh_out_points = _mesh_out_points[:, [0, 2, 1]]
    
    vertices_dtype = _mesh_out_points.dtype
    
    
    # 输入输出尺寸对齐 Z 轴 上下边界
    _mesh_inp_points_up = _mesh_inp_points.max(axis=0)
    _mesh_inp_points_down = _mesh_inp_points.min(axis=0)
    _mesh_inp_points_z_length = _mesh_inp_points_up[1] - _mesh_inp_points_down[1]

    _mesh_out_points_up = _mesh_out_points.max(axis=0)
    _mesh_out_points_down = _mesh_out_points.min(axis=0)
    _mesh_out_points_z_length = _mesh_out_points_up[1] - _mesh_out_points_down[1]
    
    # 对 in 归一化
    _mesh_inp_points_norm = (_mesh_inp_points - (_mesh_inp_points_up + _mesh_inp_points_down) / 2) / _mesh_inp_points_z_length # 移动到中心, 归一化
    print("_mesh_inp_points_norm", _mesh_inp_points_norm.shape, _mesh_inp_points_norm.max(axis=0), _mesh_inp_points_norm.min(axis=0))
    
    # 对 out 归一化
    _mesh_out_points_norm = (_mesh_out_points - (_mesh_out_points_up + _mesh_out_points_down) / 2) / _mesh_out_points_z_length # 移动到中心, 归一化
    print("_mesh_out_points2", _mesh_out_points_norm.shape, _mesh_out_points_norm.max(axis=0), _mesh_out_points_norm.min(axis=0))
    
    
    
    # # 把 out 的 z 对齐到 inp的 z范围
    # _mesh_out_points2 = _mesh_out_points2 * _mesh_inp_points_z_length + (_mesh_inp_points_up + _mesh_inp_points_down) / 2 # 按照z轴范围缩放到 out 的 范围, 移动到对应位置
    # print("_mesh_out_points2", _mesh_out_points2.shape, _mesh_out_points2.max(axis=0), _mesh_out_points2.min(axis=0))



    # 旋转粗对齐
    _mesh_out_points_norm_downsample = _mesh_out_points_norm[np.random.randint(0, len(_mesh_out_points_norm), size=_len)]
    _mesh_inp_points_norm_downsample = _mesh_inp_points_norm[np.random.randint(0, len(_mesh_inp_points_norm), size=_len)]

    
    # vertices = coarse_align_point_clouds(_mesh_out_points, coords.cpu().numpy()[:, :3])(vertices)
    # mesh.vertices = coarse_align_by_ransac(_mesh_out_points, _mesh_inp_points2)(mesh.vertices)
    t = coarse_align_by_ransac_y_only(_mesh_out_points_norm_downsample, _mesh_inp_points_norm_downsample, num_trials=num_trials)
    _mesh_out_points3 = t(_mesh_out_points_norm)
    # mesh.vertices = (mesh.vertices - _mesh_out_points_z_mid) * _mesh_inp_points_z_length / _mesh_out_points_z_length + _mesh_inp_points_z_mid
    _mesh_out_points3 = _mesh_out_points3.astype(vertices_dtype)

    # # 输入输出尺寸对齐 Z 轴 上下边界
    # _mesh_out_points3 = (_mesh_out_points3 - (_mesh_out_points_up + _mesh_out_points_down) / 2) / _mesh_out_points_z_length
    _mesh_out_points3 = _mesh_out_points3 * _mesh_inp_points_z_length + (_mesh_inp_points_up + _mesh_inp_points_down) / 2
    _mesh_out_points3 = _mesh_out_points3[:, [0, 2, 1]]
    return _mesh_out_points3

                        
                    
import trimesh
def put_back_mesh(
        mesh:trimesh.Trimesh, 
        transformation1: np.ndarray, 
        transformation2: np.ndarray, 
        global_center_point: np.ndarray,
        global_scale: float,
        gt_pcd_world: o3d.geometry.PointCloud,
        output_dir: str,
        debug_dir: str = None,
    ) -> trimesh.Trimesh:
    original_mesh = mesh # (N, 3)
    mesh = None

    # 坐标系变换
    transformation1_inv = np.linalg.inv(transformation1)
    transformation2_inv = np.linalg.inv(transformation2)
    
    
    
    
    


    # 变换 vertices 
    vertices = deepcopy(original_mesh.vertices) # (N, 3)
    vertices = np.concatenate([vertices, np.ones((vertices.shape[0], 1))], axis=-1) # (N, 4)
    vertices = vertices @ transformation2_inv.T
    vertices = vertices @ transformation1_inv.T
    if debug_dir:
        mesh = deepcopy(original_mesh)
        mesh.vertices = vertices[:, :3]
        # mesh.export(f"{debug_dir}/1_transformation12_inv.glb")
    

    # 映射到世界坐标系
    vertices = vertices[:, :3] * 2 * global_scale +  global_center_point[None]
    # if debug_dir:
    mesh = deepcopy(original_mesh)
    mesh.vertices = vertices
    # mesh.export(f"{debug_dir}/2_global_scale_center.glb")
    
    
    # z 轴单位向量, 变换后的位置
    z_norm = np.array([[0, 0, 1, 1]])
    z_norm = z_norm @ transformation2_inv.T
    z_norm = z_norm @ transformation1_inv.T
    
    # 粗略判断尺寸和中心点
    pred_center = (vertices.max(0) + vertices.min(0)) / 2
    pred_size = vertices.max(0) - vertices.min(0)
    pred_size_diagonal = (pred_size**2).sum()**0.5 + 1e-8
    gt_points = np.asarray(gt_pcd_world.points)
    gt_center = (gt_points.max(0) + gt_points.min(0)) / 2
    gt_size = gt_points.max(0) - gt_points.min(0)
    
    # 对角线
    gt_size_diagonal = (gt_size**2).sum()**0.5 + 1e-8
    center_dis = ((pred_center - gt_center)**2).sum() ** 0.5
    center_dis_norm = center_dis / gt_size_diagonal
    scale_diff = pred_size_diagonal / gt_size_diagonal
    
    success = (
        1
        and bool(center_dis_norm < 0.5) # 中心点距离
        and bool(0.5 < scale_diff < 2.0) # 尺度比例 不能大于2倍
        and bool(z_norm[0, 2] > 0) # 上下翻转在 90度以内
        and not np.isnan(vertices).any()
    )
    
    assert isinstance(success, bool), f"success: {success}, type: {type(success)}"
    with open(f"{output_dir}/align_result.json", "w") as f:
        json.dump({
            "success": success,
            "center_dis_norm": center_dis_norm,
            "scale_diff": scale_diff,
            "vertices_z_norm": z_norm[0, 2],
        }, f)
    if success:
        mesh.export(f"{output_dir}/aligned.glb")
        return 
    else:
        mesh.export(f"{output_dir}/aligned_failed.glb")
    
    # 按照 俯视图 旋转
    mesh_rotated = deepcopy(original_mesh)
    # mesh_rotated.export(f"{output_dir}/3_debug_before_align.glb")
    mesh_rotated.vertices = align_by_z_axis_rot(
        _mesh_inp_points=np.asarray(gt_pcd_world.points),
        _mesh_out_points=mesh_rotated.vertices,
        num_trials=200,
        _len=1000,
    )
    mesh_rotated.export(f"{output_dir}/aligned.glb")
    return 

    
    
    
    
    
    
        
def align_images_to_generated_mesh(
    multiimages: List[str], # 输入图像
    multidepths: List[str], # 输入深度图
    infos: dict, # 输入信息
    
    # ------ 生成的mesh -----
    coords_n: np.ndarray, # 输入坐标
    mesh: trimesh.Trimesh, # 输入mesh
    # mesh_o3d, 
    outputs_gaussian_0, # 输入高斯
    
    
    # ------ 输出 -----
    output_dir: str, # 输出目录
    
    
    # ------ 参数 -----
    # 读取图片
    # preprocess_by_mask: bool = False, # 是否使用掩码预处理
    # 如何使用输入的深度图信息
    get_point_depth_mode: Literal["multidepths", "vggt"] = "multidepths",
    # 注册的时候渲染
    registration_render_num_frames: int = 30, # 注册帧数
    # registration_render_method: Literal["sphere_hammersley_sequence", "sphere_hammersley_sequence_offset"] = "sphere_hammersley_sequence",    
    debug_dir: Optional[str] = None,
    gt_pcd_world: o3d.geometry.PointCloud = None,
) -> Tuple[dict, str, str, str]:
    """
    Convert an image to a 3D model and extract GLB file.

    Args:
        image (Image.Image): The input image.
        multiimages (List[Tuple[Image.Image, str]]): The input images in multi-image mode.
        is_multiimage (bool): Whether is in multi-image mode.
        seed (int): The random seed.
        ss_guidance_strength (float): The guidance strength for sparse structure generation.
        ss_sampling_steps (int): The number of sampling steps for sparse structure generation.
        slat_guidance_strength (float): The guidance strength for structured latent generation.
        slat_sampling_steps (int): The number of sampling steps for structured latent generation.
        multiimage_algo (Literal["multidiffusion", "stochastic"]): The algorithm for multi-image generation.
        mesh_simplify (float): The mesh simplification factor.
        texture_size (int): The texture resolution.

    Returns:
        dict: The information of the generated 3D model.
        str: The path to the video of the 3D model.
        str: The path to the extracted GLB file.
        str: The path to the extracted GLB file (for download).
    """
    multiimages_path, multidepths_path = multiimages, multidepths
    assert len(multiimages_path) > 0, "No images found"
    assert len(multiimages_path) == len(multidepths_path), f"len(multiimages): {len(multiimages_path)}, len(multidepths): {len(multidepths_path)}"
    assert len(multiimages_path) == len(infos), f"len(multiimages): {len(multiimages_path)}, len(infos): {len(infos)}"
    # if debug_dir is None:
    # debug_dir = os.path.join(output_dir, "debug")
    multiimages = [Image.open(x) for x in multiimages_path]
    multidepths = [Image.open(x) for i,x in enumerate(multidepths_path)]
    # 给 multiimages 添加 Alpha 通道
    for i in range(len(multiimages)):
        multiimages[i], mask = rgb_to_rgba_with_mask(multiimages[i], use_mask=True)
        mask: np.ndarray
        multidepths[i] = add_mask_to_depth(multidepths[i], cv2.resize(mask, multidepths[i].size, interpolation=cv2.INTER_NEAREST))
        # 值除以100
        multidepths[i] = Image.fromarray(np.array(multidepths[i]) / 1000.0)
        # 均匀化
        
        
    
    
    if debug_dir:
        os.makedirs(f"{debug_dir}/original_images", exist_ok=True)
        os.makedirs(f"{debug_dir}/original_depth_images", exist_ok=True)
        for i, img in enumerate(multiimages):
            img.save(f"{debug_dir}/original_images/{i}.png")
            with open(f"{debug_dir}/original_images/{i}_{img.mode}.txt", "w") as f:
                json.dump({"idx": i, "mode": img.mode}, f)
        for i, img in enumerate(multidepths):
            img = np.asarray(img).copy()
            img = (img /10 * 255).astype(np.uint8) # 最大范围10米
            img = Image.fromarray(img)
            img.save(f"{debug_dir}/original_depth_images/{i}.png")



    if debug_dir:
        os.makedirs(f"{debug_dir}/processed_images", exist_ok=True)
        os.makedirs(f"{debug_dir}/processed_depth_images", exist_ok=True)
        for i, img in enumerate(multiimages):
            img.save(f"{debug_dir}/processed_images/{i}.png")
        for i, img in enumerate(multidepths):
            img = np.asarray(img).copy()
            img = (img /10 * 255).astype(np.uint8) # 最大范围10米
            img = Image.fromarray(img)
            img.save(f"{debug_dir}/processed_depth_images/{i}.png")
    # multiimages[0].save(f"{output_dir}/preview_0.png")
    

    # image_files = multiimages

    print("Refine ing")
    
    if get_point_depth_mode == "vggt":
        raise NotImplementedError("Not implemented multiimages resize part")
        # ============================= 读取图片 =====================================
        images, alphas = load_and_preprocess_images_v2([(x, 0) for x in multiimages])
        _N, _C, _H, _W = images.shape
        if debug_dir:
            os.makedirs(f"{debug_dir}/vggt_processed_images", exist_ok=True)
            for i in range(len(images)):
                torchvision.utils.save_image(images[i], f"{debug_dir}/vggt_processed_images/images_{i}.png")
                torchvision.utils.save_image(alphas[i], f"{debug_dir}/vggt_processed_images/alphas_{i}.png")
        assert alphas.shape == (_N, 1, _H, _W), f"alphas.shape: {alphas.shape}"
        images, alphas = images.to(device), alphas.to(device)
        down_pcd, point_map_perframe = get_vggt_world_points(images, alphas)
    elif get_point_depth_mode == "multidepths":


        # debug_down_pcd, debug_point_map_perframe = get_vggt_world_points(images, alphas)
        point_map_by_unprojection = []
        point_map_perframe_valid = []
        for info_i, info in enumerate(infos):
            RT = torch.tensor(to_homogeneous(info["gt_RT"]), dtype=torch.float32).to(device).to(device)
            K = torch.tensor(np.array(info["gt_depth_K"], dtype=np.float32), dtype=torch.float32).to(device)
            # resize
            # K[:2] = K[:2] * multidepths_ratios[info_i]
            # # pad
            # K[0,2] += multidepths_pad_starts[info_i][0]
            # K[1,2] += multidepths_pad_starts[info_i][1]
            # corners_gt = np.asarray(info["corners"])
            
            depth_gt = torch.tensor(np.array(multidepths[info_i]), dtype=torch.float32).to(device)
            xyz, valid = unproject(depth_gt, K, RT, max_depth=10.0)
            
            
            if 0:
                _width, _height = multidepths[info_i].size
                UdVdD = torch.stack(torch.meshgrid(
                    torch.arange(0, _width, device=device),
                    torch.arange(0, _height, device=device), 
                    indexing="xy"
                ), dim=-1) * depth_gt[...,None] # (518, 518, 2)
                UdVdD = torch.cat([UdVdD, depth_gt[...,None]], dim=-1) # (518, 518, 3)
                UdVdD = torch.linalg.inv(K) @ (UdVdD.reshape(_width*_height, 3).T) # (3, 3) @ (3, 518*518) -> (3, 518*518)
                UdVdD = torch.cat([UdVdD, torch.ones_like(UdVdD[0:1])], dim=0) # (4, 518*518)
                xyz2 = RT @ UdVdD # (4, 518*518)
                xyz2 = xyz2[:3, :].T.reshape(_height, _width, 3)
            else:
                xyz2 = None
                
            if 0:
                xyz3 = torch.from_numpy(np.array(gt_pcd_world.points, dtype=np.float32)).to(device) # (N, 3)
                xyz3 = torch.cat([xyz3, torch.ones_like(xyz3[...,:1])], dim=-1) # (N, 4)
                UdVdD = torch.linalg.inv(RT) @ xyz3.T # (4, N), 相机坐标系
                UdVdD = K @ UdVdD[:3] # (3, 3) @ (3, N) -> (3, N) 图像坐标系
                uv = (UdVdD[:2, :] / UdVdD[2:3, :]).T # (N, 2) 图像坐标系 
                uvd = torch.cat([uv, UdVdD[2:3, :].T], dim=-1) # (N, 3)
                fake_depth_map = points_to_depth_map(uvd, _height, _width, device=device)
            else:
                fake_depth_map = None
                
            # )
            
            if debug_dir:
                # depth_gt = torch.tensor(np.array(multidepths[info_i]), dtype=torch.float32).to(device)
                # xyz, valid = unproject(depth_gt, K, RT, max_depth=10.0)
                os.makedirs(f"{debug_dir}/vggt_processed_point_map_perframe_processing", exist_ok=True)
                cv2.imwrite(f"{debug_dir}/vggt_processed_point_map_perframe_processing/depth_gt_{info_i}.png", (np.array(multidepths[info_i]) / 10 * 255).astype(np.uint8))
                if fake_depth_map is not None:
                    cv2.imwrite(f"{debug_dir}/vggt_processed_point_map_perframe_processing/depth_gt_{info_i}_pcd_project.png", (fake_depth_map.cpu().numpy() / 10 * 255).astype(np.uint8))
                    overlay1 = (fake_depth_map.cpu().numpy() / 5 * 255).clip(0, 255).astype(np.uint8)[..., None]
                    overlay2 = (np.array(multidepths[info_i]) / 5 * 255).clip(0, 255).astype(np.uint8)[..., None    ]
                    overlay3 = (np.array(multidepths[info_i]) / 5 * 255).clip(0, 255).astype(np.uint8)[..., None]
                    # 按照 rgb 的顺序拼接
                    overlay = np.concatenate([overlay1, overlay2, overlay3], axis=-1)
                    cv2.imwrite(f"{debug_dir}/vggt_processed_point_map_perframe_processing/depth_gt_{info_i}_overlay.png", overlay)
                _pcd = o3d.geometry.PointCloud()
                _pcd.points = o3d.utility.Vector3dVector(xyz[valid].cpu().numpy())
                o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe_processing/xyz_valid_{info_i}.ply", _pcd)
                if xyz2 is not None:
                    _pcd = o3d.geometry.PointCloud()
                    _pcd.points = o3d.utility.Vector3dVector(xyz2[valid].cpu().numpy())
                    o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe_processing/xyz2_valid_{info_i}.ply", _pcd)
                o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe_processing/gt_pcd_world.ply", gt_pcd_world)
                
            # xyz = xyz[valid]
            point_map_by_unprojection.append(xyz)
            point_map_perframe_valid.append(valid)
            
            
            
            
        point_map_by_unprojection = torch.stack(point_map_by_unprojection, dim=0) # (7, 518, 518, 3)
        point_map_perframe_valid = torch.stack(point_map_perframe_valid, dim=0) # (7, 518, 518)
        point_map_clean = point_map_by_unprojection[point_map_perframe_valid] # (N, 3)
        if debug_dir:
            os.makedirs(f"{debug_dir}/vggt_processed_point_map_perframe_processing_clean", exist_ok=True)
            _pcd = o3d.geometry.PointCloud()
            _pcd.points = o3d.utility.Vector3dVector(point_map_clean.cpu().numpy())
            o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe_processing_clean/point_map_clean.ply", _pcd)
            _pcd = o3d.geometry.PointCloud()
            _pcd.points = o3d.utility.Vector3dVector(coords_n)
            o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe_processing_clean/coords_n.ply", _pcd)
            mesh.export(f"{debug_dir}/vggt_processed_point_map_perframe_processing_clean/mesh.ply")
            # o3d.io.write_triangle_mesh(
            #     f"{debug_dir}/vggt_processed_point_map_perframe_processing_clean/mesh_o3d.ply", 
            #     mesh_o3d,
            #     write_ascii=True,
            # )
            
            
            
        global_center_point = point_map_clean.mean(dim=0) # (3)
        global_scale = np.percentile((point_map_clean - global_center_point[None]).norm(dim=-1).cpu().numpy(), 98)
        
        point_map_perframe = (point_map_by_unprojection - global_center_point[None,None,None]) / (2 * global_scale) # (7, 518, 518, 3,)
        point_map_clean_2 = point_map_perframe[point_map_perframe_valid]
        if debug_dir:
            o3d.io.write_point_cloud(
                f"{debug_dir}/vggt_processed_point_map_perframe_processing_clean/point_map_clean_2.ply", 
                o3d.geometry.PointCloud(o3d.utility.Vector3dVector(point_map_clean_2.cpu().numpy()))
            )
        
        
        
        
        point_map_perframe[~point_map_perframe_valid] = 127/255  # (7, 518, 518, 3)
        point_map_perframe_valid_np = point_map_perframe_valid.cpu().numpy()
        point_map_perframe_valid_pil = [Image.fromarray(x) for x in point_map_perframe_valid_np]
        point_map_perframe_np = [x.cpu().numpy() for x in point_map_perframe]
        
        point_map_perframe_pils1 = [Image.fromarray(x[...,0]) for x in point_map_perframe_np]
        point_map_perframe_pils2 = [Image.fromarray(x[...,1]) for x in point_map_perframe_np]
        point_map_perframe_pils3 = [Image.fromarray(x[...,2]) for x in point_map_perframe_np]



        # ============================= resize和pad图片 =====================================
        long_edge = 518
        

        _rp = ResizePasteCrop(long_edge, scale_ratio=1.2, debug_root=f"{debug_dir}/resize_paste_crop_debug" if debug_dir else None)
        _rp_d = ResizePasteCrop(long_edge, scale_ratio=1.2, paste_value=127/255)
        multiimages_masks = [np.array(x)[:,:,3] for x in multiimages]
        multiimages = [_rp(x, m, i) for i, (x, m) in enumerate(zip(multiimages, multiimages_masks))]
        multidepths = [_rp_d(x, cv2.resize(m, x.size, interpolation=cv2.INTER_NEAREST)) for x, m in zip(multidepths, multiimages_masks)]
        point_map_perframe_pils1 = [_rp_d(x, cv2.resize(m, x.size, interpolation=cv2.INTER_NEAREST)) for x, m in zip(point_map_perframe_pils1, multiimages_masks)]
        point_map_perframe_pils2 = [_rp_d(x, cv2.resize(m, x.size, interpolation=cv2.INTER_NEAREST)) for x, m in zip(point_map_perframe_pils2, multiimages_masks)]
        point_map_perframe_pils3 = [_rp_d(x, cv2.resize(m, x.size, interpolation=cv2.INTER_NEAREST)) for x, m in zip(point_map_perframe_pils3, multiimages_masks)]
        point_map_perframe_valid_pil = [_rp(x, cv2.resize(m, x.size, interpolation=cv2.INTER_NEAREST)) for x, m in zip(point_map_perframe_valid_pil, multiimages_masks)]
        point_map_perframe_valid_np = [np.array(x) for x in point_map_perframe_valid_pil]
        point_map_perframe_np = [np.stack([x1, x2, x3], axis=-1) for x1, x2, x3 in zip(point_map_perframe_pils1, point_map_perframe_pils2, point_map_perframe_pils3)]
        point_map_perframe = torch.stack([torch.tensor(x).to(device) for x in point_map_perframe_np], dim=0) # (7, 518, 518, 3)
        point_map_perframe_valid = torch.stack([torch.tensor(x).to(device) for x in point_map_perframe_valid_np], dim=0) # (7, 518, 518)
        
        
        # multidepths_all = [resize_and_pad_by_long_edge(x, 518) for x in multidepths]
        # multidepths_ratios = [x[1] for x in multidepths_all]
        # multidepths_pad_starts = [x[2] for x in multidepths_all]
        # 统一所有的图片为同一个模式, 这里选RGBA
        # for i in range(len(multiimages)):
        #     assert multiimages[i].mode == "RGBA", f"img.mode: {multiimages[i].mode}"
        

        if debug_dir:
            os.makedirs(f"{debug_dir}/_resize_and_paste_crop", exist_ok=True)
            for i in range(len(multiimages)):
                multiimages[i].save(f"{debug_dir}/_resize_and_paste_crop/I{i}_multiimages.png")
                _i  = np.asarray(multidepths[i]).copy()
                _i = (_i / 10 * 255).astype(np.uint8)
                Image.fromarray(_i).save(f"{debug_dir}/_resize_and_paste_crop/I{i}_multidepths.png")
                _i = point_map_perframe_np[i].copy()
                _i = ((_i - _i.min()) / (_i.max() - _i.min()) * 200).astype(np.uint8)
                Image.fromarray(_i).save(f"{debug_dir}/_resize_and_paste_crop/I{i}_point_map_perframe.png")
        print("point_map_perframe", point_map_perframe.shape, point_map_perframe.min(), point_map_perframe.max())


        
        point_map_perframe = point_map_perframe.permute(0,3,1,2) # (7, 3, 518, 518)
        pointcloud = point_map_perframe.permute(0,2,3,1)[point_map_perframe_valid]
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud.cpu().numpy())
        voxel_size = 1/64
        down_pcd = pcd.voxel_down_sample(voxel_size)

        pointclouds = []
        down_pcds = []
        for i in range(point_map_perframe.shape[0]):
            world_points_i = point_map_perframe.permute(0,2,3,1)[i][point_map_perframe_valid[i]]
            _pcd = o3d.geometry.PointCloud()
            _pcd.points = o3d.utility.Vector3dVector(world_points_i.cpu().numpy()[::10])
            _down_pcd = _pcd.voxel_down_sample(voxel_size)
            pointclouds.append(_pcd)
            down_pcds.append(_down_pcd)

        # point_map_perframe, (7, 3, 518, 518), (-0.5, 0.5)
        if debug_dir:
            os.makedirs(f"{debug_dir}/vggt_processed_point_map_perframe", exist_ok=True)
            o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe/world_points_down_pcd.ply", down_pcd)
            for i in range(point_map_perframe.shape[0]):
                o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe/world_points_{i}.ply", pointclouds[i])
                o3d.io.write_point_cloud(f"{debug_dir}/vggt_processed_point_map_perframe/world_points_{i}_downsample.ply", down_pcds[i])
        torch.cuda.empty_cache()
        
        
        
        
        
        # 转换image格式为rgb+alpha
        images, alphas = [], []
        for i in range(len(multiimages)):
            img = multiimages[i]
            rgb = TF.ToTensor()(img.convert("RGB"))
            alpha = TF.ToTensor()(img)[3:]
            images.append(rgb)
            alphas.append(alpha)
        images = torch.stack(images)
        alphas = torch.stack(alphas)
        _N, _C, _H, _W = images.shape
        assert images.shape == (_N, _C, _H, _W), f"images.shape: {images.shape}"
        assert alphas.shape == (_N, 1, _H, _W), f"alphas.shape: {alphas.shape}"
    else:
        raise ValueError(f"Invalid get_point_depth_mode: {get_point_depth_mode}")



    # ============================= 对生成mesh, 随机渲染30视角 =====================================
    video, rend_extrinsics, rend_intrinsics = render_multiview(
        outputs_gaussian_0, 
        num_frames=registration_render_num_frames
    )
    rend_extrinsics = torch.stack(rend_extrinsics, dim=0)
    rend_intrinsics = torch.stack(rend_intrinsics, dim=0)
    
    
    
    # ============================= 对于渲染的30个视角 + 1个输入图像，VGGT估计外参 =====================================
    target_extrinsics = []
    target_intrinsics = []
    target_transforms = []
    target_fitnesses = []
    areas = []
    for k in range(len(multiimages)):
        try:
            images = torch.stack([TF.ToTensor()(render_image) for render_image in video['color']] + [TF.ToTensor()(multiimages[k].convert("RGB"))], dim=0)
            # if len(images) == 0:
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=VGGT_dtype):
                    # predictions = vggt_model(images.cuda())
                    aggregated_tokens_list, ps_idx = VGGT_model.aggregator(images[None].cuda())
                pose_enc = VGGT_model.camera_head(aggregated_tokens_list)[-1]
            extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
            extrinsic, intrinsic = extrinsic[0], intrinsic[0]
            extrinsic = torch.cat([extrinsic, torch.tensor([0,0,0,1])[None,None].repeat(extrinsic.shape[0], 1, 1).to(extrinsic.device)], dim=1)
            del aggregated_tokens_list, ps_idx


        # ============================= [对每个输入图像] 获得  输入图像  在  生成mesh坐标系 下的 内外参 target_extrinsic =====================================
        # 直接找一个旋转角相同的, 直接拿其外参来用
            if 1:
                target_extrinsic, target_intrinsic = align_camera(registration_render_num_frames, extrinsic, intrinsic, rend_extrinsics, rend_intrinsics)
                fxy = target_intrinsic[:,0,0]
                target_intrinsic_tmp = target_intrinsic.clone()
                target_intrinsic_tmp[:,:2] = target_intrinsic_tmp[:,:2] / 518
            else:
                pass



            target_extrinsic_list = [target_extrinsic]
            iou_list = []
            iterations = 3
            for i in range(iterations + 1):
                j = 0
                
                # ---- [对每个输入图像] 渲染 target_extrinsic 下的 图像和深度 -----
                rend = render_utils.render_frames(outputs_gaussian_0, target_extrinsic, target_intrinsic_tmp, {'resolution': 518, 'bg_color': (0, 0, 0)}, need_depth=True)
                rend_image = rend['color'][j] # (518, 518, 3)
                rend_depth = rend['depth'][j] # (3, 518, 518)
                
                
                # ----  ----
                depth_single = rend_depth[0].astype(np.float32)   # (H, W)
                mask = (depth_single != 0).astype(np.uint8)  # 
                kernel = np.ones((3, 3), np.uint8)
                mask_eroded = cv2.erode(mask, kernel, iterations=3)
                depth_eroded = depth_single * mask_eroded
                rend_depth_eroded = np.stack([depth_eroded]*3, axis=0)

                rend_image = torch.tensor(rend_image).permute(2,0,1) / 255
                target_image = images[registration_render_num_frames:].to(target_extrinsic.device)[j]
                original_size = (rend_image.shape[1], rend_image.shape[2])
                

                
                mask_rend = (rend_image.detach().cpu() > 0).any(dim=0)
                mask_target = (target_image.detach().cpu() > 0).any(dim=0)
                intersection = (mask_rend & mask_target).sum().item()
                
                # ---- 评价当前估计的相机位姿与真实输入图像在像素/前景掩码上的重合度，进而判断这个位姿是否合理 ----
                union = (mask_rend | mask_target).sum().item()
                iou = intersection / union if union > 0 else 0.0
                iou_list.append(iou)

                if debug_dir:
                    os.makedirs(f'{debug_dir}/matched_iou_results', exist_ok=True)
                    torchvision.utils.save_image(rend_image, f'{debug_dir}/matched_iou_results/Matched_K{k}_I{i}_rend_image.png')
                    torchvision.utils.save_image(target_image, f'{debug_dir}/matched_iou_results/Matched_K{k}_I{i}_target_image.png')
                    cv2.imwrite(f'{debug_dir}/matched_iou_results/Matched_K{k}_I{i}_rend_mask.png', (mask_rend.cpu().numpy() * 255).astype(np.uint8))
                    cv2.imwrite(f'{debug_dir}/matched_iou_results/Matched_K{k}_I{i}_target_mask.png', (mask_target.cpu().numpy() * 255).astype(np.uint8))
                    with open(f'{debug_dir}/matched_iou_results/Matched_K{k}_I{i}_iou_{iou}.txt', 'w') as f:
                        f.write(f'{iou}')

                if i == iterations:
                    break
                
                
                # ---- 微调位姿 ----
                rend_image = rend_image * torch.from_numpy(mask_eroded[None]).to(rend_image.device)
                rend_image_pil = Image.fromarray((rend_image.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8))
                target_image_pil = Image.fromarray((target_image.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8))
                try:
                    target_extrinsic[j:j+1], matches_im0, matches_im1 = refine_pose_mast3r(
                        rend_image_pil, target_image_pil, original_size, 
                        fxy[j:j+1], 
                        target_extrinsic[j:j+1], 
                        rend_depth_eroded
                    )    
                    if debug_dir:
                        visualize_matches(
                            rend_image_pil, target_image_pil, 
                            matches_im0, matches_im1, max_num_samples=300, 
                            save_path=f"{debug_dir}/matched_mast3r_results/Matched_K{k}_I{i}_matches.png"
                        )
                except Exception as e:
                    print(f"Error in refine_pose_mast3r: {e}")
                    pass
                target_extrinsic_list.append(target_extrinsic[j:j+1])
            
            
            idx = iou_list.index(max(iou_list))
            target_extrinsic[j:j+1] = target_extrinsic_list[idx]
            
            # ------------------ 选择 iou 最大的一个 做配准 ------------------
            try:
                target_transform, fitness = pointcloud_registration(
                    rend_image_pil, target_image_pil, 
                    original_size, fxy[j:j+1], target_extrinsic[j:j+1], 
                    rend_depth_eroded, point_map_perframe[k].cpu().numpy()
                )
            except Exception as e:
                print(f"Error in pointcloud_registration: {e}")
                target_transform = np.eye(4)
                fitness = -1
            
            
            target_transforms.append(target_transform)
            target_fitnesses.append(fitness)
            target_extrinsics.append(target_extrinsic[j:j+1])
            target_intrinsics.append(target_intrinsic_tmp[j:j+1])
        except Exception as e:
            print(f"Error in target_extrinsic: {e}")
            target_transforms.append(None)
            target_fitnesses.append(-1)
            target_extrinsics.append(None)
            target_intrinsics.append(None)
        
    target_extrinsics = torch.cat(target_extrinsics, dim=0)
    target_intrinsics = torch.cat(target_intrinsics, dim=0)
    with open(f"{output_dir}/target_fitnesses.txt", "w") as f:
        for x in target_fitnesses:
            f.write(f"{x}\n")
    # target_fitnesses_filtered = [x if x < 1 else -1 for x in target_fitnesses]
    target_fitnesses_filtered = [x if x < 1 else -1 for x in target_fitnesses]
    assert len(target_fitnesses_filtered) == len(target_transforms), f"len(target_fitnesses_filtered): {len(target_fitnesses_filtered)}, len(target_fitnesses): {len(target_fitnesses)}"
    best_idx = target_fitnesses.index(max(target_fitnesses_filtered))
    # areas
    
    if debug_dir:
        debug_dir_align = f"{debug_dir}/align"
        os.makedirs(debug_dir_align, exist_ok=True)
    else:
        debug_dir_align = None
        
    # =================== 保存 coords_n  ==============================
    pcd = o3d.geometry.PointCloud()
    # pcd.points = o3d.utility.Vector3dVector(coords_n[:,1:].cpu().numpy() / 64 - 0.5)
    # assert coords_n.max() <= 0.55 and coords_n.min() >= -0.55, f"coords_n[:, 1:].max(): {coords_n[:, 1:].max()}, coords_n[:, 1:].min(): {coords_n[:, 1:].min()}"
    pcd.points = o3d.utility.Vector3dVector(coords_n)
    if debug_dir_align:
        o3d.io.write_point_cloud(f"{debug_dir_align}/z_align__pcd__coords.ply", pcd)

        
    for idx in range(len(target_transforms)):
        align_by_transform(
            down_pcds[idx],
            pcd,
            target_transforms[idx],
            save_dir = debug_dir_align,
            prefix = f"t{idx}"
        )
        # put_back_mesh(
        #     target_transforms[best_idx],
        #     transformation2,
        #     debug_dir_align = f"{debug_dir}/all_put_back",
        #     prefix = f"t{idx}"
        # )

    transformation2 = align_by_transform(
        down_pcds[best_idx],
        pcd,
        target_transforms[best_idx],
        save_dir = f"{debug_dir}/best_align" if debug_dir else None,
        prefix = f"t{best_idx}"
    )
    global_center_point = global_center_point.cpu().numpy()
    np.savez(
        f"{output_dir}/target_transforms_best.npz",
        target_transforms=target_transforms[best_idx],
        transformation2=transformation2,
        global_scale = global_scale,
        global_center_point = global_center_point,
    ) 
    put_back_mesh(
        mesh = mesh,
        transformation1 = target_transforms[best_idx],
        transformation2 = transformation2,
        global_scale = global_scale,
        global_center_point = global_center_point,
        # suffix = f"t{best_idx}",
        output_dir = output_dir,
        debug_dir = debug_dir,
        gt_pcd_world = gt_pcd_world,
    )
    
    # is_fail = False
    # # =================== 按照 target_transform 做变换 ==============================
    # down_pcd_align = copy.deepcopy(down_pcd).transform(target_transform)
    # o3d.io.write_point_cloud(f"{output_dir}/t{best_idx}_align__down_pcd_align.ply", down_pcd_align)
    # pass
    
    # reg_p2p = o3d.pipelines.registration.registration_icp(
    #     down_pcd_align, pcd, 0.01, np.eye(4),
    #     o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
    #     o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration = 10000))
    # down_pcd_align_2 = copy.deepcopy(down_pcd_align).transform(reg_p2p.transformation)
    # # input_points = torch.tensor(np.asarray(down_pcd_align_2.points)).to(extrinsic.device).float()
    # # input_points = ((input_points + 0.5).clip(0, 1) * 63).to(torch.int32)
    # o3d.io.write_point_cloud(f"{output_dir}/t{best_idx}_align__down_pcd_align_2.ply", down_pcd_align_2)
    # torch.cuda.empty_cache()


    
    #  = * 2 * global_scale +  global_center_point[None,None,None]

    

def extract_gaussian(state: dict, user_dir) -> Tuple[str, str]:
    """
    Extract a Gaussian splatting file from the generated 3D model.
    
    This function is called when the user clicks "Extract Gaussian" button.
    It converts the 3D model state into a .ply file format containing
    Gaussian splatting data for advanced 3D applications.

    Args:
        state (dict): The state of the generated 3D model containing Gaussian data

    Returns:
        Tuple[str, str]: Paths to the extracted Gaussian file (for display and download)
    """
    assert isinstance(user_dir, str)
    gs, _ = unpack_state(state)
    gaussian_path = os.path.join(user_dir, 'sample.ply')
    gs.save_ply(gaussian_path)
    torch.cuda.empty_cache()
    return gaussian_path, gaussian_path


def prepare_multi_example() -> List[Image.Image]:
    multi_case = list(set([i.split('_')[0] for i in os.listdir("assets/example_multi_image")]))
    images = []
    for case in multi_case:
        _images = []
        for i in range(1, 9):
            if os.path.exists(f'assets/example_multi_image/{case}_{i}.png'):
                img = Image.open(f'assets/example_multi_image/{case}_{i}.png')
                W, H = img.size
                img = img.resize((int(W / H * 512), 512))
                _images.append(np.array(img))
        if len(_images) > 0:
            images.append(Image.fromarray(np.concatenate(_images, axis=1)))
    return images


# def split_image(image: Image.Image) -> List[Image.Image]:
#     """
#     Split a multi-view image into separate view images.
    
#     This function is called when users select multi-image examples that contain
#     multiple views in a single concatenated image. It automatically splits them
#     based on alpha channel boundaries and preprocesses each view.
    
#     Args:
#         image (Image.Image): A concatenated image containing multiple views
        
#     Returns:
#         List[Image.Image]: List of individual preprocessed view images
#     """
#     image = np.array(image)
#     alpha = image[..., 3]
#     alpha = np.any(alpha>0, axis=0)
#     start_pos = np.where(~alpha[:-1] & alpha[1:])[0].tolist()
#     end_pos = np.where(alpha[:-1] & ~alpha[1:])[0].tolist()
#     images = []
#     for s, e in zip(start_pos, end_pos):
#         images.append(Image.fromarray(image[:, s:e+1]))
#     return [preprocess_image(image) for image in images]

# def demo():
#     multiimages = glob.glob("assets/example_multi_image/SpongeBob_*.png")
#     generate_and_extract_glb(
#         multiimages = multiimages,
#         output_dir = "output/20251031_demo6/SpongeBob/",
#     )
    
def check_once(input_root):
    if not os.path.exists(f"{input_root}/masked_image/sam_mask_sam2"):
        print(f"No masked_image/sam_mask_sam2 in {input_root}")
        return False
    names = [x.split(".")[0] for x in os.listdir(f"{input_root}/masked_image/sam_mask_sam2")]
    if len(names) == 0:
        print(f"No names in {input_root}/masked_image/sam_mask_sam2")
        return False
    multiimages = [f"{input_root}/masked_image/sam_mask_sam2/{x}.png" for x in names]
    if len(multiimages) == 0:
        return False
    
    for x in multiimages:
        try:
            Image.open(x)
        except Exception as e:
            print("Image open error", x)
            return False
    
    multidepths = [f"{input_root}/gt/{x}/depth.png" for x in names]
    for x in multidepths:
        try:
            Image.open(x)
        except Exception as e:
            print("Image open error", x)
            return False
    
        
    gaussian_path = f"{input_root}/output/sample.ply"
    try:
        plydata = PlyData.read(gaussian_path)
    except Exception as e:
        print(f"Error loading ply file: {e}")
        return False
    if len(multiimages) != len(names):
        return False
    return True
import numpy as np
def filter_by_mask_area_and_boundary(
        masks, 
        area_ratio=0.5,
        boundary_ratio=2, 
    ):
    ori_mask_infos = []
    for idx, mask in enumerate(masks):
        h, w = mask.shape
        boundary_pixels = int(
            mask[0, :].sum()
            + mask[-1, :].sum()
            + mask[:, 0].sum()
            + mask[:, -1].sum()
        )
        area = mask.sum()
        ori_mask_infos.append({
            "idx": idx,
            "boundary_pixels": boundary_pixels,
            "area": area,
        })
        
    
    # 过滤掉边界像素过少的
    mask_infos = ori_mask_infos
    min_boundary_pixels = min([x["boundary_pixels"] for x in mask_infos])
    mask_infos = [x for x in mask_infos if x["boundary_pixels"] <= min_boundary_pixels * boundary_ratio]
    if len(mask_infos) == 0:
        return [max(ori_mask_infos, key=lambda x: x["area"])["idx"]]
    
    # 过滤掉面积过小的
    ori_mask_infos = mask_infos
    max_area = max([x["area"] for x in mask_infos])
    mask_infos = [x for x in mask_infos if x["area"] >= max_area * area_ratio]
    if len(mask_infos) == 0:
        return [max(ori_mask_infos, key=lambda x: x["area"])["idx"]]
    return [x["idx"] for x in mask_infos]  

def gs_load_ply(self, path):
    plydata = PlyData.read(path)

    xyz = np.stack((np.asarray(plydata.elements[0]["x"]),
                    np.asarray(plydata.elements[0]["y"]),
                    np.asarray(plydata.elements[0]["z"])),  axis=1)
    opacities = np.asarray(plydata.elements[0]["opacity"])[..., np.newaxis]

    features_dc = np.zeros((xyz.shape[0], 3, 1))
    features_dc[:, 0, 0] = np.asarray(plydata.elements[0]["f_dc_0"])
    features_dc[:, 1, 0] = np.asarray(plydata.elements[0]["f_dc_1"])
    features_dc[:, 2, 0] = np.asarray(plydata.elements[0]["f_dc_2"])

    if self.sh_degree > 0:
        extra_f_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("f_rest_")]
        extra_f_names = sorted(extra_f_names, key = lambda x: int(x.split('_')[-1]))
        assert len(extra_f_names)==3*(self.sh_degree + 1) ** 2 - 3
        features_extra = np.zeros((xyz.shape[0], len(extra_f_names)))
        for idx, attr_name in enumerate(extra_f_names):
            features_extra[:, idx] = np.asarray(plydata.elements[0][attr_name])
        # Reshape (P,F*SH_coeffs) to (P, F, SH_coeffs except DC)
        features_extra = features_extra.reshape((features_extra.shape[0], 3, (self.max_sh_degree + 1) ** 2 - 1))

    scale_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("scale_")]
    scale_names = sorted(scale_names, key = lambda x: int(x.split('_')[-1]))
    scales = np.zeros((xyz.shape[0], len(scale_names)))
    for idx, attr_name in enumerate(scale_names):
        scales[:, idx] = np.asarray(plydata.elements[0][attr_name])

    rot_names = [p.name for p in plydata.elements[0].properties if p.name.startswith("rot")]
    rot_names = sorted(rot_names, key = lambda x: int(x.split('_')[-1]))
    rots = np.zeros((xyz.shape[0], len(rot_names)))
    for idx, attr_name in enumerate(rot_names):
        rots[:, idx] = np.asarray(plydata.elements[0][attr_name])
        
    # convert to actual gaussian attributes
    xyz = torch.tensor(xyz, dtype=torch.float, device=self.device)
    features_dc = torch.tensor(features_dc, dtype=torch.float, device=self.device).transpose(1, 2).contiguous()
    if self.sh_degree > 0:
        features_extra = torch.tensor(features_extra, dtype=torch.float, device=self.device).transpose(1, 2).contiguous()
    opacities = torch.sigmoid(torch.tensor(opacities, dtype=torch.float, device=self.device))
    scales = torch.exp(torch.tensor(scales, dtype=torch.float, device=self.device))
    rots = torch.tensor(rots, dtype=torch.float, device=self.device)
    
    # convert to _hidden attributes
    self._xyz = (xyz - self.aabb[None, :3]) / self.aabb[None, 3:]
    self._features_dc = features_dc
    if self.sh_degree > 0:
        self._features_rest = features_extra
    else:
        self._features_rest = None
    self._opacity = self.inverse_opacity_activation(opacities) - self.opacity_bias
    _s = torch.square(scales) - self.mininum_kernel_size ** 2
    _s = _s.clip(1e-9, None)
    self._scaling = self.inverse_scaling_activation(torch.sqrt(_s)) - self.scale_bias
    self._rotation = rots - self.rots_bias[None, :]
    
    
    # assert -1000 < self._scaling < 1000, f"可能是nan"
    if not torch.isfinite(self._scaling).all():
        print("nan in scaling")
        # self.scaling_activation(self._scaling + self.scale_bias)
        # torch.square(scales) + self.mininum_kernel_size ** 2
        # torch.sqrt(scales)
        
            
        
    
def process_once(input_root, output_root, obj_id, filter_poor_images=True, debug=False):
    if os.path.exists(f"{output_root}/aligned.glb"):
        return
    # "data/20251030_demo6/data/926a2fff-3fc7-4c79-8cbe-f319ecc0d6e8"
    names = [x.split(".")[0] for x in os.listdir(f"{input_root}/masked_image/sam_mask_sam2")]
    
    if filter_poor_images:
        _multiimages = [f"{input_root}/masked_image/sam_mask_sam2/{x}.png" for x in names]
        _multiimages = [Image.open(x) for x in _multiimages]
        _multimasks = [rgb_to_rgba_with_mask(deepcopy(x), use_mask=True)[1] for x in _multiimages]
        idxs = filter_by_mask_area_and_boundary(_multimasks)
        names = [names[i] for i in idxs]
    
    
    multiimages = [f"{input_root}/masked_image/sam_mask_sam2/{x}.png" for x in names]
    multidepths = [f"{input_root}/gt/{x}/depth.png" for x in names]
    gaussian_path = f"{input_root}/output/sample.ply"
    mesh_path = f"{input_root}/output/sample.glb"
    gt_ply_path = f"{input_root}/pcds/{obj_id}.ply"
    
    gs = Gaussian(
        aabb=[-0.5, -0.5, -0.5, 1.0, 1.0, 1.0],
        sh_degree=0,
        mininum_kernel_size=0.0009,
        scaling_bias=0.004,
        opacity_bias=0.1,
        scaling_activation='softplus',
    )
    gs_load_ply(gs, gaussian_path)
    
    assert gs is not None
    mesh = trimesh.load(mesh_path, process=False, force="mesh")
    # mesh_o3d = o3d.io.read_triangle_mesh(mesh_path)
    coords_n = _voxelize(mesh_path, np.eye(3)) # (N, 3)
    saveworld_to_trellis = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]]) # trellis -> saveworld
    trellis_to_saveworld = np.linalg.inv(saveworld_to_trellis)
    coords_n = coords_n @ trellis_to_saveworld
    mesh.vertices = mesh.vertices @ trellis_to_saveworld # saveworld -> trellis
    # os.makedirs(f"{output_root}/", exist_ok=True)
    # mesh.export(f"{output_root}/debug_123_inp_mesh.glb")
    
    
    saveworld_to_trellis_homogeneous = np.eye(4)
    saveworld_to_trellis_homogeneous[:3, :3] = saveworld_to_trellis 
    # mesh_o3d = mesh_o3d.transform(saveworld_to_trellis_homogeneous)
    assert coords_n.shape[1] == 3 and len(coords_n.shape) == 2, f"coords.shape: {coords_n.shape}"
    
    
    gt_pcd_world = o3d.io.read_point_cloud(gt_ply_path)
    
    with open(f"{input_root}/info.json", "r") as f:
        info_list = json.load(f)
    info_dict = {}
    for x in info_list:
        if x["timestamp"] not in info_dict:
            info_dict[x["timestamp"]] = x
        else:
            raise ValueError("timestamp duplicate")
    infos = [info_dict[int(x)] for x in names]
    os.makedirs(f"{output_root}", exist_ok=True)
    # shutil.copy(gt_ply_path, f"{output_root}/gt_pcd.ply")
    
    _p = np.asarray(gt_pcd_world.points)
    gt_pcd_world_downsampled = deepcopy(gt_pcd_world).voxel_down_sample(voxel_size=max(_p.max(0) - _p.min(0))/64)
    o3d.io.write_point_cloud(f"{output_root}/gt_pcd_downsampled.ply", gt_pcd_world_downsampled)
    
    align_images_to_generated_mesh(
        multiimages = multiimages,
        multidepths = multidepths,
        infos = infos,
        mesh = mesh,
        # mesh_o3d = mesh_o3d,
        outputs_gaussian_0 = gs,
        coords_n = coords_n,
        output_dir = output_root,
        gt_pcd_world = gt_pcd_world,
        debug_dir=f"{output_root}/debug" if debug else None,
    )
    # with open(f"{output_root}/success.txt", "w") as f:
    #     f.write("success")
        
# import time
# import datetime
# def main():
#     ROOT = "data/20251031_demo_94/"
#     OUTPUT_ROOT = "./output/20251031_demo_94_align_251105_v2/"
#     for scene_name in os.listdir(ROOT):
#         if not os.path.isdir(f"{ROOT}/{scene_name}"):
#             print(f"Not a directory: {f"{ROOT}/{scene_name}"}")
#             continue
#         else:
#             print(f"Is a directory: {f"{ROOT}/{scene_name}"}")
#         obj_ids = os.listdir(f"{ROOT}/{scene_name}")
#         obj_ids = [x for x in obj_ids if os.path.isdir(f"{ROOT}/{scene_name}/{x}")]
#         obj_ids = [
#             "40dd9b0d-fab8-4c2c-824d-824a3949b3b2",
#             "586d4310-409a-426f-bd7d-ac64886d4c14",
#             "1e95446b-6dd6-4491-9c62-73fbd509f8fe",
#             "3ea32193-af1a-4384-98ed-f31bcb930a24",
#             # "40466b89-7893-4a5a-9e59-75d937dc8201",
#             # "526cd717-28c5-4f77-80b2-63e05b90a684",
#         ]
#         print(f"Found {len(obj_ids)} objects")
#         obj_ids = [x for x in tqdm(obj_ids, desc="checking") if check_once(f"{ROOT}/{scene_name}/{x}")]
#         print(f"Left {len(obj_ids)} objects")
#         for obj_id in obj_ids:
#             if obj_id in ["aligned", "instances.json", "scene.ply"]:
#                 continue
#             if not os.path.isdir(f"{ROOT}/{scene_name}/{obj_id}"):
#                 continue
#             print("开始时间", datetime.datetime.now())
#             start_time = time.time()
#             process_once(
#                 f"{ROOT}/{scene_name}/{obj_id}", 
#                 f"{OUTPUT_ROOT}/{scene_name}/{obj_id}", 
#                 obj_id, 
#                 # debug=True
#                 debug=False
#             )
#             print("结束时间", datetime.datetime.now())
#             print("耗时", time.time()- start_time)

# import sys
# sys.path.append("wheels/vggt")
# from wheels.vggt.vggt.models.vggt import VGGT

# # Launch the Gradio app
# if __name__ == "__main__":
#     VGGT_dtype = torch.float32
#     VGGT_model = VGGT.from_pretrained("Stable-X/vggt-object-v0-1")
#     VGGT_model = VGGT_model.to("cuda")
#     del VGGT_model.depth_head
#     del VGGT_model.track_head
#     VGGT_model.eval()
    
    
#     # pipeline = Pipeline(device=device)
#     # pipeline:TrellisVGGTTo3DPipeline = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
#     # pipeline = TrellisVGGTTo3DPipeline.from_pretrained("weights/trellis-vggt-v0-1")
#     # pipeline.cuda()
#     # pipeline.VGGT_model.cuda()
#     # pipeline.birefnet_model.cuda()
#     # pipeline.dreamsim_model.cuda()
#     mast3r_model = AsymmetricMASt3R.from_pretrained("naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric").cuda().eval() 
#     main()