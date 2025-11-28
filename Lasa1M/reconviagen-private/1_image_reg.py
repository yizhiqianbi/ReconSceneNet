import json
import os
from typing import Dict, List, Tuple

import numpy as np


def _to_homogeneous(rt: np.ndarray) -> np.ndarray:
    """Ensure extrinsics are 4x4 by adding the homogeneous row when needed."""
    rt = np.asarray(rt, dtype=np.float32)
    if rt.shape == (4, 4):
        return rt
    if rt.shape == (3, 4):
        bottom = np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
        return np.vstack((rt, bottom))
    raise ValueError(f"Unsupported RT shape {rt.shape}; expected 3x4 or 4x4")



def get_K_RT_for_timestamp(time_stamp, obj_dir, info_list):
    info = next((item for item in info_list if str(item['timestamp']) == str(time_stamp)), None)
    if info is None:
        return None
    return info["gt_depth_K"], info["gt_RT"]



def load_data(scene_dir: str, obj_id: str):
    obj_path = os.path.join(scene_dir, obj_id)
    masked_img_path = os.path.join(obj_path, "masked_image", "sam_mask_sam2")

    masked_img_paths: List[int] = []
    if os.path.isdir(masked_img_path):
        masked_img_ids = os.listdir(masked_img_path)
        masked_img_paths = [
            int(os.path.splitext(mid)[0])
            for mid in masked_img_ids
            if mid.lower().endswith((".png", ".jpg", ".jpeg"))
        ]
    # masked_img_paths.sort()

    glb_path = os.path.join(obj_path, "output", "sample.glb")
    ply_path = os.path.join(obj_path, "output", "sample.ply")

    pcd_path = os.path.join(obj_path, "pcds", f"{obj_id}.pcd")

    info_path = os.path.join(obj_path, "info.json")

    with open(info_path, 'r') as f:
        info_list = json.load(f)

    intrinsics = []
    extrinsics = []
    for time_stamp in masked_img_paths:
        intrinsic, extrinsic = get_K_RT_for_timestamp(time_stamp, obj_path, info_list)
        intrinsics.append(intrinsic)
        extrinsics.append(extrinsic)
    


    return masked_img_paths, glb_path, ply_path, pcd_path, intrinsics, extrinsics


masked_img_paths, glb_path, ply_path, pcd_path, intrinsics, extrinsics = load_data("/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444526","6d42bfc2-a731-490b-bf8a-4253c9a8bbd6")

exit()



import spaces
import os
#os.environ['ATTN_BACKEND'] = 'xformers'
os.environ['SPCONV_ALGO'] = 'native'
import numpy as np
import imageio
import uuid
from PIL import Image
from trellis.pipelines import TrellisVGGTTo3DPipeline
from trellis.utils import render_utils, postprocessing_utils
from trellis.utils.general_utils import *
from trellis.representations import Gaussian, MeshExtractResult
from easydict import EasyDict as edict
import trimesh
import torch
import trellis.modules.sparse as sp
import json
import utils3d
import torchvision.transforms as T
from trellis.modules.utils import *
from dataset import *
import json, pyexr
import sys
from wheels.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
from wheels.vggt.vggt.utils.load_fn import load_and_preprocess_images
from typing import *
from PIL import Image
import copy
import argparse
sys.path.append("wheels")
from wheels.mast3r.model import AsymmetricMASt3R
from wheels.mast3r.fast_nn import fast_reciprocal_NNs
from wheels.dust3r.dust3r.inference import inference
from wheels.dust3r.dust3r.utils.image import load_images_new
import cv2
import logging
_logger = logging.getLogger(__name__)
device = "cuda" if torch.cuda.is_available() else "cpu"

import open3d as o3d

from torchvision import transforms as TF


MAX_SEED = np.iinfo(np.int32).max
TMP_DIR = "tmp/Trellis-demo"
os.environ['GRADIO_TEMP_DIR'] = './tmp/outputs'
os.environ["PATH"] += os.path.join(os.getcwd(), "binvox")
os.makedirs(TMP_DIR, exist_ok=True)


def load_with_mask(image_dir, mask_dir, k=None):
    # masked_img_paths
    # load from 

    return imgs


def preprocess_images(images: List[Tuple[Image.Image, str]], k: int):
    """
    Preprocess a list of input images.
    
    Args:
        images (List[Tuple[Image.Image, str]]): The input images.
        
    Returns:
        List[Image.Image]: The preprocessed images.
    """
    images = [image[0] for image in images]
    
    processed_images = []
    rgba_count = 0

    for i, image in enumerate(images):
        if i < k:
            processed_images.append(pipeline.preprocess_image(image))
        else:
            img = pipeline.preprocess_image(image, recenter=False, no_background=True)
            if img.mode == "RGBA":  
                processed_images.append(img)
                rgba_count += 1
                
    return processed_images, rgba_count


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
    return target_extrinsic_final


def visualize_matches_with_lines(rend_image_pil, target_image_pil, matches_im0, matches_im1, save_path, radius=3, thickness=1):

    img1 = np.array(rend_image_pil.convert("RGB"))
    img2 = np.array(target_image_pil.convert("RGB"))

    concat_img = cv2.hconcat([img1, img2])
    h1, w1 = img1.shape[:2]
    
    for (x1, y1), (x2, y2) in zip(matches_im0.astype(int), matches_im1.astype(int)):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        cv2.circle(concat_img, (int(x1), int(y1)), radius, color, -1)
        cv2.circle(concat_img, (int(x2) + w1, int(y2)), radius, color, -1)
        cv2.line(concat_img, (int(x1), int(y1)), (int(x2) + w1, int(y2)), color, thickness)

    cv2.imwrite(save_path, concat_img)
    
    
def pointcloud_registration(rend_image_pil, target_image_pil, original_size, fxy, target_extrinsic, rend_depth, target_pointmap, save_dir, id_image):
    
    images_mast3r = load_images_new([rend_image_pil, target_image_pil], size=512, square_ok=True)
    with torch.no_grad():
        output = inference([tuple(images_mast3r)], mast3r_model, device, batch_size=1, verbose=False)
    view1, pred1 = output['view1'], output['pred1']
    view2, pred2 = output['view2'], output['pred2']
    del output
    desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

    # find 2D-2D matches between the two images
    matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8, device=device, dist='dot', block_size=2**13)

    # ignore small border around the edge
    H0, W0 = view1['true_shape'][0]

    valid_matches_im0 = (matches_im0[:, 0] >= 3) & (matches_im0[:, 0] < int(W0) - 3) & (matches_im0[:, 1] >= 3) & (matches_im0[:, 1] < int(H0) - 3)

    H1, W1 = view2['true_shape'][0]
    valid_matches_im1 = (matches_im1[:, 0] >= 3) & (matches_im1[:, 0] < int(W1) - 3) & (matches_im1[:, 1] >= 3) & (matches_im1[:, 1] < int(H1) - 3)
 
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
        
    #visualize_matches_with_lines(rend_image_pil, target_image_pil, matches_im0, matches_im1, os.path.join(save_dir, f"matches_with_points_{id_image}.png"),
    #                             radius=1, thickness=1)
    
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
    scale_1 = dist_1[dist_1 < np.percentile(dist_1, 90)].mean()
    dist_2 = np.linalg.norm(points_3D_at_pixels_2 - points_3D_at_pixels_2.mean(axis=0), axis=1)
    scale_2 = dist_2[dist_2 < np.percentile(dist_2, 90)].mean()
    points_3D_at_pixels_2 = points_3D_at_pixels_2 * (scale_1 / scale_2)
    
    pcd_1 = o3d.geometry.PointCloud()
    pcd_1.points = o3d.utility.Vector3dVector(points_3D_at_pixels)
    pcd_2 = o3d.geometry.PointCloud()
    pcd_2.points = o3d.utility.Vector3dVector(points_3D_at_pixels_2)
    indices = np.arange(points_3D_at_pixels.shape[0])
    correspondences = np.stack([indices, indices], axis=1)
    correspondences = o3d.utility.Vector2iVector(correspondences)

    ransac_distance_threshold = 0.03
    ransac_n = 5
    ransac_max_iter = 10000
    ransac_confidence = 10000

    result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
        pcd_2,
        pcd_1,
        correspondences,
        ransac_distance_threshold,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=ransac_n,
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(ransac_max_iter, ransac_confidence),
    )
    _logger.info(
        "RANSAC registration: fitness=%.4f, inlier_rmse=%.4f, inliers=%d/%d (threshold=%.3f, n=%d, max_iter=%d)",
        result.fitness,
        result.inlier_rmse,
        len(result.correspondence_set),
        len(indices),
        ransac_distance_threshold,
        ransac_n,
        ransac_max_iter,
    )

    est_pt2pt = o3d.pipelines.registration.TransformationEstimationPointToPoint(False)
    svd_transform = est_pt2pt.compute_transformation(pcd_2, pcd_1, correspondences)

    transformation_matrix = result.transformation.copy()

    # Compare residual errors between the direct SVD solution and RANSAC refined transform
    src_points = np.asarray(pcd_2.points)
    dst_points = np.asarray(pcd_1.points)

    pcd_2_ransac = copy.deepcopy(pcd_2)
    pcd_2_ransac.transform(transformation_matrix)
    residual_ransac = np.asarray(pcd_2_ransac.points) - dst_points
    rmse_ransac = float(np.sqrt(np.mean(np.sum(residual_ransac ** 2, axis=1))))

    pcd_2_svd = copy.deepcopy(pcd_2)
    pcd_2_svd.transform(svd_transform)
    residual_svd = np.asarray(pcd_2_svd.points) - dst_points
    rmse_svd = float(np.sqrt(np.mean(np.sum(residual_svd ** 2, axis=1))))

    transform_delta = np.linalg.norm(transformation_matrix - svd_transform, ord='fro')
    _logger.info(
        "RANSAC vs SVD: rmse_ransac=%.4f, rmse_svd=%.4f, transform_delta(Frobenius)=%.6f",
        rmse_ransac,
        rmse_svd,
        transform_delta,
    )
    
    pcd_1_filename = os.path.join(save_dir, f"{id_image}_pcd1_keypoints.ply")
    pcd_2_filename = os.path.join(save_dir, f"{id_image}_pcd2_keypoints.ply")
    #o3d.io.write_point_cloud(pcd_1_filename, pcd_1)
    #o3d.io.write_point_cloud(pcd_2_filename, pcd_2)

    pcd_2_aligned = copy.deepcopy(pcd_2)
    pcd_2_aligned.transform(transformation_matrix)
    pcd_2_aligned_filename = os.path.join(save_dir, f"{id_image}_pcd2_keypoints_aligned.ply")
    #o3d.io.write_point_cloud(pcd_2_aligned_filename, pcd_2_aligned)
    
    transformation_matrix[:3,:3] = transformation_matrix[:3,:3] * (scale_1 / scale_2)
    
    H, W = scene_coordinates_gs.shape[1], scene_coordinates_gs.shape[2]
    pts_src = scene_coordinates_gs.reshape(3, -1).T
    pcd_scene_src = o3d.geometry.PointCloud()
    pcd_scene_src.points = o3d.utility.Vector3dVector(pts_src)
    #o3d.io.write_point_cloud(os.path.join(save_dir, f"{id_image}_scene_coords_src.ply"), pcd_scene_src)

    pts_tgt = target_pointmap.reshape(3, -1).T
    pcd_scene_tgt = o3d.geometry.PointCloud()
    pcd_scene_tgt.points = o3d.utility.Vector3dVector(pts_tgt)
    #o3d.io.write_point_cloud(os.path.join(save_dir, f"{id_image}_vggt.ply"), pcd_scene_tgt)

    pcd_scene_tgt_aligned = copy.deepcopy(pcd_scene_tgt)
    pcd_scene_tgt_aligned.transform(transformation_matrix)
    #o3d.io.write_point_cloud(os.path.join(save_dir, f"{id_image}_vggt_aligned.ply"), pcd_scene_tgt_aligned)
    
    result_full = o3d.pipelines.registration.evaluate_registration(pcd_scene_src, pcd_scene_tgt_aligned, 
                                                              max_correspondence_distance=0.05, transformation=np.eye(4))
    
    return transformation_matrix, result.fitness, result_full.fitness


def align_camera(num_frames, extrinsic, intrinsic, rend_extrinsics, rend_intrinsics):
    
    focal_x = intrinsic[:num_frames,0,0].mean()
    focal_y = intrinsic[:num_frames,1,1].mean()
    focal = (focal_x + focal_y) / 2
    rend_focal = (rend_intrinsics[0][0,0] + rend_intrinsics[0][1,1]) * 518 / 2

    focal_scale = rend_focal / focal

    extrinsic_tmp = extrinsic.clone()
    if num_frames == 1:
        scale = 1.
    else:
        scale = (rend_extrinsics.inverse()[:,:3,3] - rend_extrinsics.inverse()[:,:3,3].mean(0)[None]).norm(dim=1).mean() \
        / (extrinsic_tmp[:num_frames].inverse()[:,:3,3] - extrinsic_tmp[:num_frames].inverse()[:,:3,3].mean(0)[None]).norm(dim=1).mean()

    extrinsic_tmp[:,:3,3] = extrinsic_tmp[:,:3,3] * scale
    transformation = torch.matmul(extrinsic_tmp[:num_frames].inverse(), rend_extrinsics)
    rot_quant = rotation2quad(transformation[:,:3,:3]).mean(0,keepdim=True)
    rot_quant = rot_quant / rot_quant.norm(dim=-1, keepdim=True)
    rotation = quad2rotation(rot_quant)[0]
    translation = transformation[:,:3,3].mean(0,keepdim=True)
    target_transformation = torch.eye(4).to(extrinsic.device)
    target_transformation[:3,:3] = rotation
    target_transformation[:3,3] = translation
    target_extrinsic = torch.matmul(extrinsic_tmp[num_frames:], target_transformation[None])  

    target_intrinsic = intrinsic[num_frames:].clone()
    fxy = (target_intrinsic[:,0,0] + target_intrinsic[:,1,1]) / 2 * focal_scale 
    target_intrinsic[:,0,0] = fxy
    target_intrinsic[:,1,1] = fxy
    return target_extrinsic, target_intrinsic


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


@spaces.GPU
def generate_3d(multiimage_prompt: List[Tuple[Image.Image, str]], seed: int, ss_guidance_strength: float, ss_sampling_steps: int, slat_guidance_strength: float,
                slat_sampling_steps: int, multiimage_algo: Literal["multidiffusion", "stochastic"], mesh_simplify: float, texture_size: int,
                num_frames: int = 30, save_dir: str = None, num_single_imgs: int = 8):
    
    os.makedirs(save_dir, exist_ok=True)
    print("Saving at:", save_dir)

    """Generate 3D model and preview video from input image."""
    if seed == -1:
        seed = np.random.randint(0, MAX_SEED)

    num_images = len(multiimage_prompt)
    image_files = [image[0] for i, image in enumerate(multiimage_prompt) if i < num_single_imgs]        # "image_files[0].shape" 512x512
    org_image_files = [image[0] for i, image in enumerate(multiimage_prompt) if i >= num_single_imgs]
    print(f"Total number of images: {num_images}, "f"Number of single images: {len(image_files)}, "f"Number of real images: {len(org_image_files)}")

    outputs, coords, ss_noise = pipeline.run(
        image=image_files,
        seed=seed,
        formats=["mesh", "gaussian"],
        preprocess_image=False,
        sparse_structure_sampler_params={
            "steps": ss_sampling_steps,
            "cfg_strength": ss_guidance_strength,
        },
        slat_sampler_params={
            "steps": slat_sampling_steps,
            "cfg_strength": slat_guidance_strength,
        },
        mode=multiimage_algo,
    )
    # vggt cam pose and cammap
    
    images, alphas = load_and_preprocess_images(multiimage_prompt)
    images, alphas = images.to(device), alphas.to(device)
    images = images[num_single_imgs:]
    alphas = alphas[num_single_imgs:]

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=pipeline.VGGT_dtype):
            # Predict attributes including cameras, depth maps, and point maps.
            images = images[None]  #[1, 16, 3, 518, 518]
            print("VGGT images shape:", images.shape)
            aggregated_tokens_list, ps_idx = pipeline.VGGT_model.aggregator(images)

        # Predict Cameras
        pose_enc = pipeline.VGGT_model.camera_head(aggregated_tokens_list)[-1]

        # Extrinsic and intrinsic matrices, following OpenCV convention (camera from world)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])     # [1, 16, 3, 4], [1, 16, 3, 3]
        point_map, point_conf = pipeline.VGGT_model.point_head(aggregated_tokens_list, images, ps_idx)      #  point map shape, point conf shape torch.Size([1, 8, 518, 518, 3]) torch.Size([1, 8, 518, 518])
        del aggregated_tokens_list
        print("point map shape, point conf shape", point_map.shape, point_conf.shape)

        mask = (alphas[:,0,...][...,None] > 0.9)
        conf_threshold = np.percentile(point_conf.cpu().numpy(), 50)
        confidence_mask = (point_conf[0] > conf_threshold) & (point_conf[0] > 1e-5)
        mask = mask & confidence_mask[...,None]

        point_map_by_unprojection = point_map[0]   # point_map shape torch.Size([8, 518, 518, 3])
        print("point_map shape", point_map_by_unprojection.shape)
        point_map_clean = point_map_by_unprojection[mask[...,0]]

        center_point = point_map_clean.mean(0)
        scale = np.percentile((point_map_clean - center_point[None]).norm(dim=-1).cpu().numpy(), 98)
        inlier_mask = (point_map_by_unprojection - center_point[None]).norm(dim=-1) <= scale
        final_mask = mask & inlier_mask[...,None]
        
        point_map_perframe = (point_map_by_unprojection - center_point[None, None, None]) / (2 * scale)
        point_map_perframe[~final_mask[...,0]] = 127/255
        point_map_perframe = point_map_perframe.permute(0,3,1,2)

        images = images[0].permute(0,2,3,1)
        images[~(alphas[:,0,...][...,None] > 0.9)[...,0]] = 0.

        vggt_extrinsic = extrinsic[0]
        vggt_extrinsic = torch.cat([vggt_extrinsic, torch.tensor([[[0,0,0,1]]]).repeat(vggt_extrinsic.shape[0], 1, 1).to(vggt_extrinsic)], dim=1)      
        vggt_intrinsic = intrinsic[0]
        vggt_intrinsic[:,:2] = vggt_intrinsic[:,:2] / 518
        vggt_extrinsic[:,:3,3] = (torch.matmul(vggt_extrinsic[:,:3,:3], center_point[None,:,None].float())[...,0] + vggt_extrinsic[:,:3,3]) / (2 * scale)

        pointcloud = point_map_perframe.permute(0,2,3,1)[final_mask[...,0]]
        idxs = torch.randperm(pointcloud.shape[0])[:min(50000, pointcloud.shape[0])]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud[idxs].cpu().numpy())
        cl, ind = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=3.0)
        inlier_cloud = pcd.select_by_index(ind)        
        o3d.io.write_point_cloud(os.path.join(save_dir, "vggt.ply"), inlier_cloud)

        json_cams_vggt = []
        for id in range(vggt_extrinsic.shape[0]):
            camera_entry = {
                    'id' : id,
                    'width' : 518,
                    'height' : 518,
                    'target_extrinsic' : vggt_extrinsic[id].cpu().numpy().tolist(),
                    'target_intrinsic' : vggt_intrinsic[id].cpu().numpy().tolist(),
                }
            json_cams_vggt.append(camera_entry)
        
        with open(os.path.join(save_dir, "cameras_vggt.json"), 'w') as file:
                json.dump(json_cams_vggt, file)
    
    torch.cuda.empty_cache()

    video, rend_extrinsics, rend_intrinsics = render_utils.render_multiview(outputs['gaussian'][0], num_frames=num_frames)
    
    rend_extrinsics = torch.stack(rend_extrinsics, dim=0)
    rend_intrinsics = torch.stack(rend_intrinsics, dim=0)
    target_extrinsics = []
    target_intrinsics = []
    results = []
    
    log_path = os.path.join(save_dir, "log.txt")
    with open(log_path, "w") as log_file:
        log_file.write("=== Log ===\n")

    # VGGT 坐标 1+30 帧 获取VGGT

    # map anygthing 部分 pose

    # frame 1 in trellis
    for k in range(len(org_image_files)):
        
        images = torch.stack([TF.ToTensor()(render_image) for render_image in video['color']] + [TF.ToTensor()(org_image_files[k].convert("RGB"))], dim=0)
        # images.shape [31, 3, 518, 518]

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=pipeline.VGGT_dtype):
                aggregated_tokens_list, ps_idx = pipeline.VGGT_model.aggregator(images[None].cuda())
            pose_enc = pipeline.VGGT_model.camera_head(aggregated_tokens_list)[-1]

        extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images.shape[-2:])
        extrinsic, intrinsic = extrinsic[0], intrinsic[0]
        extrinsic = torch.cat([extrinsic, torch.tensor([0,0,0,1])[None,None].repeat(extrinsic.shape[0], 1, 1).to(extrinsic.device)], dim=1)
        del aggregated_tokens_list, ps_idx

        # num_frames, extrinsic.shape, intrinsic.shape, rend_extrinsics.shape, rend_intrinsics.shape
        # 30 torch.Size([31, 4, 4]) torch.Size([31, 3, 3]) torch.Size([30, 4, 4]) torch.Size([30, 3, 3]
        target_extrinsic, target_intrinsic = align_camera(num_frames, extrinsic, intrinsic, rend_extrinsics, rend_intrinsics)
        # target_extrinsic.shape, target_intrinsic.shape [1,4,4],[1,3,3]

        fxy = target_intrinsic[:,0,0]
        target_intrinsic_tmp = target_intrinsic.clone()
        target_intrinsic_tmp[:,:2] = target_intrinsic_tmp[:,:2] / 518
        
        n_base = 4          
        n = n_base
        i = 0
        prev_iou = -1.0
        
        try:
            while i < n:
                
                j = 0
                rend = render_utils.render_frames(outputs['gaussian'][0], target_extrinsic, target_intrinsic_tmp, {'resolution': 518, 'bg_color': (0, 0, 0)}, need_depth=True)
                rend_image = rend['color'][j]   # (518, 518, 3)
                rend_depth = rend['depth'][j]   # (3, 518, 518)

                rend_image = torch.tensor(rend_image).permute(2,0,1) / 255
                target_image = images[num_frames:].to(target_extrinsic.device)[j]
                original_size = (rend_image.shape[1], rend_image.shape[2])

                import torchvision
                #torchvision.utils.save_image(rend_image, os.path.join(save_dir, f"rend_image_{k}.png"))
                #torchvision.utils.save_image(target_image, os.path.join(save_dir, f"target_image_{k}.png"))
                rend_image_cpu = rend_image.detach().cpu()
                target_image_cpu = target_image.detach().cpu()
                combined = torch.cat([rend_image_cpu, target_image_cpu], dim=2)
                torchvision.utils.save_image(combined, os.path.join(save_dir, f"compare_rend_target_{k}.png"))
                
                mask_rend = (rend_image_cpu > 0).any(dim=0)
                mask_target = (target_image_cpu > 0).any(dim=0)
                intersection = (mask_rend & mask_target).sum().item()
                union = (mask_rend | mask_target).sum().item()
                iou = intersection / union if union > 0 else 0.0
                
                log_file = open(log_path, "a")
                log_file.write(f"k={k}, iter={i}, IoU={iou:.4f}\n")
                log_file.close()
                
                if prev_iou >= 0 and iou + 5e-2 < prev_iou:  
                    with open(log_path, "a") as log_file:
                        log_file.write(f"IoU drops: last {prev_iou:.4f} → now {iou:.4f}, stop\n")
                    break
                prev_iou = iou
                    
                rend_image_pil = Image.fromarray((rend_image.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8))
                target_image_pil = Image.fromarray((target_image.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8))

                if i == (n_base-1):  
                    if iou < 0.5:
                        n = 10  
                        log_file = open(log_path, "a")
                        log_file.write(f"↳ IoU={iou:.4f} < 0.5 → 延长当前优化至 n={n}\n")
                        log_file.close()
               
                if i < (n-1):
                    target_extrinsic[j:j+1] = refine_pose_mast3r(rend_image_pil, target_image_pil, original_size, fxy[j:j+1], target_extrinsic[j:j+1], rend_depth)     # (1， 4， 4)
                                 
                i += 1
                
            target_transform, fitness, fitness_full = pointcloud_registration(rend_image_pil, target_image_pil, original_size, fxy[j:j+1], target_extrinsic[j:j+1], rend_depth, 
                                                                                      point_map_perframe[k].cpu().numpy(), save_dir, k)
            mask_area = (alphas[k, 0] > 0.9).sum().item()
            results.append((k, mask_area, fitness, fitness_full, target_transform))
            
            log_file = open(log_path, "a")
            log_file.write(f"k={k}, mask_area={mask_area}, fitness={fitness}, fitness_full={fitness_full}\n")
            log_file.close()
                    
            target_extrinsics.append(target_extrinsic[j:j+1])
            target_intrinsics.append(target_intrinsic_tmp[j:j+1])
            
        except Exception as e:
            print(f"Skipping k={k} due to error: {e}")
            continue 
        
    target_extrinsics = torch.cat(target_extrinsics, dim=0)
    target_intrinsics = torch.cat(target_intrinsics, dim=0)
    
    json_cams = []
    for id in range(target_extrinsics.shape[0]):
        camera_entry = {
                'id' : id,
                'width' : 518,
                'height' : 518,
                'target_extrinsic' : target_extrinsics[id].cpu().numpy().tolist(),
                'target_intrinsic' : target_intrinsics[id].cpu().numpy().tolist(),
            }
        json_cams.append(camera_entry)
    
    with open(os.path.join(save_dir, "cameras.json"), 'w') as file:
            json.dump(json_cams, file)
    
    results_sorted = sorted(results, key=lambda x: x[1], reverse=True)
    top3 = results_sorted[:3]
    candidates = [r for r in top3 if r[3] <= 0.7]
    if len(candidates) > 0:
        best_k, best_area, best_fitness, best_fitness_full, best_transform = max(candidates, key=lambda x: x[3])
    else:
        best_k, best_area, best_fitness, best_fitness_full, best_transform = min(top3, key=lambda x: abs(x[3] - 0.7))
    np.save(os.path.join(save_dir, "target_transform.npy"), best_transform)
    
    with open(log_path, "a") as log_file:
        log_file.write(f"Best: k={best_k}, mask_area={best_area}, fitness_full={best_fitness_full}\n")

    pcd_align = copy.deepcopy(inlier_cloud)
    pcd_align.transform(best_transform)
    o3d.io.write_point_cloud(os.path.join(save_dir,"vggt_aligned.ply"), pcd_align)
    
    # Save video and mesh
    output_id = "reconviagen"
    video_path = os.path.join(save_dir, f"{output_id}_preview.mp4")
    mesh_path = os.path.join(save_dir, f"{output_id}.obj")

    video_geo = render_utils.render_video(outputs['mesh'][0],num_frames=120)['normal']
    video_color = render_utils.render_video(outputs['gaussian'][0], num_frames=120)['color']
    video = [np.concatenate([video_color[i], video_geo[i]], axis=1) for i in range(len(video_color))]
    imageio.mimsave(video_path, video, fps=15)
    
    gs = outputs['gaussian'][0]
    xyz = gs.get_xyz.detach().cpu().numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    o3d.io.write_point_cloud("trellis_gs_pcd.ply", pcd)
    
    mesh = outputs['mesh'][0]
    generated_mesh = postprocessing_utils.to_glb(gs, mesh, simplify=mesh_simplify, texture_size=texture_size, verbose=False)
    generated_mesh.export(mesh_path)
    torch.cuda.empty_cache()

    return video_path, mesh_path


if __name__ == "__main__":       

    parser = argparse.ArgumentParser(description="3D generation with TrellisVGGT pipeline")

    parser.add_argument("--dir1", type=str, required=True, help="Path to the first dataset directory")
    parser.add_argument("--dir2", type=str, required=True, help="Path to the second dataset directory")
    parser.add_argument("--save_dir", type=str, required=True, help="Path to save output files")
    parser.add_argument("--num_single_imgs", type=int, default=10, help="Number of single images to sample from dir1")

    args = parser.parse_args()

    pipeline = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
    pipeline.cuda()
    pipeline.VGGT_model.cuda()
    pipeline.birefnet_model.cuda()
    pipeline.dreamsim_model.cuda()
    mast3r_model = AsymmetricMASt3R.from_pretrained("naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric").cuda().eval() 

    dir1 = args.dir1
    dir2 = args.dir2
    save_dir = args.save_dir
    num_single_imgs = args.num_single_imgs

    imgs1 = load_with_mask(os.path.join(dir1, "images"), os.path.join(dir1, "masks"), k=num_single_imgs)
    imgs2 = load_with_mask(os.path.join(dir2, "images"), os.path.join(dir2, "masks"))
    multiimage_prompt = imgs1 + imgs2
    multiimage_prompt, num_real_imgs = preprocess_images(multiimage_prompt, num_single_imgs)
    multiimage_prompt = [(img, None) for img in multiimage_prompt]

    video_path, mesh_path = generate_3d(
    multiimage_prompt=multiimage_prompt,
    seed=0,
    ss_guidance_strength=7.5,
    ss_sampling_steps=30,
    slat_guidance_strength=3.0,
    slat_sampling_steps=12,
    multiimage_algo="multidiffusion", 
    mesh_simplify=0.95,           
    texture_size=1024,
    num_frames=30,   
    save_dir=save_dir,
    num_single_imgs=num_single_imgs
    )
    print("Generated video:", video_path)
    print("Generated mesh:", mesh_path)
