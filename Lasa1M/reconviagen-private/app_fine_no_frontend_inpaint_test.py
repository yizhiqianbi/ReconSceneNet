#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ReconViaGen — headless batch runner (no Gradio)
- Reads images from: {scene_dir}/{obj_id}/selected_view/masked
- Writes outputs into: {scene_dir}/{obj_id}/output/(sample.mp4, sample.glb[, sample.ply])

Usage:
  python app_fine_nofront.py \
    --scene_dir "/root/autodl-tmp/hubin/LASA1M/data/48018404_by_obj_id" \
    --refine Yes \
    --registration_num_frames 30
"""

import os
import sys
import glob
import argparse
import shutil
import copy
import warnings

os.environ['SPCONV_ALGO'] = 'native'
# Use FlashAttention v2 for both dense and sparse attention backends
os.environ['ATTN_BACKEND'] = 'flash_attn'
os.environ['SPARSE_ATTN_BACKEND'] = 'flash_attn'

from typing import *
import numpy as np
import torch
import imageio
from easydict import EasyDict as edict
from PIL import Image
from torchvision import transforms as TF

import cv2
import open3d as o3d

# --- Trellis & wheels imports (same as your original) ---
from trellis.pipelines import TrellisVGGTTo3DPipeline
from trellis.representations import Gaussian, MeshExtractResult
from trellis.utils import render_utils
from trellis.utils.general_utils import *

sys.path.append("wheels")
from wheels.vggt.vggt.utils.load_fn import load_and_preprocess_images
from wheels.vggt.vggt.utils.pose_enc import pose_encoding_to_extri_intri
USE_MAST3R = False  # set by CLI in main()
try:
    from wheels.mast3r.model import AsymmetricMASt3R
    from wheels.mast3r.fast_nn import fast_reciprocal_NNs
    from wheels.dust3r.dust3r.inference import inference
    from wheels.dust3r.dust3r.utils.image import load_images_new
    MAST3R_AVAILABLE = True
except Exception:
    MAST3R_AVAILABLE = False

# -----------------------------
# Globals
# -----------------------------
MAX_SEED = np.iinfo(np.int32).max
TMP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tmp')
os.makedirs(TMP_DIR, exist_ok=True)
device = "cuda" if torch.cuda.is_available() else "cpu"

# -----------------------------
# Helpers (original logic kept)
# -----------------------------
def preprocess_image(image: Image.Image) -> Image.Image:
    return pipeline.preprocess_image(image)

def preprocess_images(images: List[Image.Image]) -> List[Image.Image]:
    return [pipeline.preprocess_image(im) for im in images]

def pack_state(gs: Gaussian, mesh: MeshExtractResult) -> dict:
    return {
        'gaussian': {
            **gs.init_params,
            '_xyz': gs._xyz.detach().cpu().numpy(),
            '_features_dc': gs._features_dc.detach().cpu().numpy(),
            '_scaling': gs._scaling.detach().cpu().numpy(),
            '_rotation': gs._rotation.detach().cpu().numpy(),
            '_opacity': gs._opacity.detach().cpu().numpy(),
        },
        'mesh': {
            'vertices': mesh.vertices.detach().cpu().numpy(),
            'faces': mesh.faces.detach().cpu().numpy(),
        },
    }

def unpack_state(state: dict) -> Tuple[Gaussian, edict]:
    gs = Gaussian(
        aabb=state['gaussian']['aabb'],
        sh_degree=state['gaussian']['sh_degree'],
        mininum_kernel_size=state['gaussian']['mininum_kernel_size'],
        scaling_bias=state['gaussian']['scaling_bias'],
        opacity_bias=state['gaussian']['opacity_bias'],
        scaling_activation=state['gaussian']['scaling_activation'],
    )
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    gs._xyz = torch.tensor(state['gaussian']['_xyz'], device=dev)
    gs._features_dc = torch.tensor(state['gaussian']['_features_dc'], device=dev)
    gs._scaling = torch.tensor(state['gaussian']['_scaling'], device=dev)
    gs._rotation = torch.tensor(state['gaussian']['_rotation'], device=dev)
    gs._opacity = torch.tensor(state['gaussian']['_opacity'], device=dev)
    mesh = edict(
        vertices=torch.tensor(state['mesh']['vertices'], device=dev),
        faces=torch.tensor(state['mesh']['faces'], device=dev),
    )
    return gs, mesh

def get_seed(randomize_seed: bool, seed: int) -> int:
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

if MAST3R_AVAILABLE:
    def refine_pose_mast3r(rend_image_pil, target_image_pil, original_size, fxy, target_extrinsic, rend_depth):
        images_mast3r = load_images_new([rend_image_pil, target_image_pil], size=512, square_ok=True)
        with torch.no_grad():
            output = inference([tuple(images_mast3r)], mast3r_model, device, batch_size=1, verbose=False)
        view1, pred1 = output['view1'], output['pred1']
        view2, pred2 = output['view2'], output['pred2']
        desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

        matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8,
                                                       device=device, dist='dot', block_size=2**13)

        H0, W0 = view1['true_shape'][0]
        valid_matches_im0 = (matches_im0[:,0] >= 3) & (matches_im0[:,0] < int(W0)-3) & (matches_im0[:,1] >= 3) & (matches_im0[:,1] < int(H0)-3)
        H1, W1 = view2['true_shape'][0]
        valid_matches_im1 = (matches_im1[:,0] >= 3) & (matches_im1[:,0] < int(W1)-3) & (matches_im1[:,1] >= 3) & (matches_im1[:,1] < int(H1)-3)
        valid_matches = valid_matches_im0 & valid_matches_im1
        matches_im0, matches_im1 = matches_im0[valid_matches], matches_im1[valid_matches]

        scale_x = original_size[1] / W0.item()
        scale_y = original_size[0] / H0.item()
        for pixel in matches_im1:
            pixel[0] *= scale_x; pixel[1] *= scale_y
        for pixel in matches_im0:
            pixel[0] *= scale_x; pixel[1] *= scale_y

        depth_map = rend_depth[0]
        fx = fy = fxy.item()
        cx, cy = original_size[1] / 2, original_size[0] / 2
        K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float32)
        dist_eff = np.zeros(4, np.float32)

        predict_c2w_ini = np.linalg.inv(target_extrinsic[0].detach().cpu().numpy()).astype(np.float32)
        initial_rvec, _ = cv2.Rodrigues(predict_c2w_ini[:3,:3])
        initial_tvec = predict_c2w_ini[:3,3]

        # backproject rend depth to world
        height, width = depth_map.shape
        x_coords, y_coords = np.meshgrid(np.arange(width), np.arange(height))
        x_norm = (x_coords - cx) / fx
        y_norm = (y_coords - cy) / fy
        Xc = depth_map * x_norm; Yc = depth_map * y_norm; Zc = depth_map
        pts_cam = np.vstack((Xc.flatten(), Yc.flatten(), Zc.flatten(), np.ones_like(Zc.flatten())))
        pts_w = predict_c2w_ini @ pts_cam
        scene_coords = pts_w[:3,:].reshape(3, original_size[0], original_size[1])

        pts3d_at = np.zeros((matches_im0.shape[0], 3), dtype=np.float32)
        for i, (x, y) in enumerate(matches_im0):
            pts3d_at[i] = scene_coords[:, int(y), int(x)]

        success, rvec, tvec, inliers = cv2.solvePnPRansac(
            pts3d_at, matches_im1.astype(np.float32), K, dist_eff,
            rvec=initial_rvec, tvec=initial_tvec, useExtrinsicGuess=True,
            reprojectionError=1.0, iterationsCount=2000, flags=cv2.SOLVEPNP_EPNP
        )
        R,_ = cv2.Rodrigues(rvec)
        trans = -R.T @ tvec
        c2w_ref = np.eye(4, dtype=np.float32)
        c2w_ref[:3,:3] = R.T
        c2w_ref[:3,3] = trans.reshape(3)
        target_extrinsic_final = torch.tensor(c2w_ref).inverse().to(device)[None].float()
        return target_extrinsic_final

    def pointcloud_registration(rend_image_pil, target_image_pil, original_size, fxy, target_extrinsic, rend_depth, target_pointmap):
        images_mast3r = load_images_new([rend_image_pil, target_image_pil], size=512, square_ok=True)
        with torch.no_grad():
            output = inference([tuple(images_mast3r)], mast3r_model, device, batch_size=1, verbose=False)
        view1, pred1 = output['view1'], output['pred1']
        view2, pred2 = output['view2'], output['pred2']
        desc1, desc2 = pred1['desc'].squeeze(0).detach(), pred2['desc'].squeeze(0).detach()

        matches_im0, matches_im1 = fast_reciprocal_NNs(desc1, desc2, subsample_or_initxy1=8,
                                                       device=device, dist='dot', block_size=2**13)

        H0, W0 = view1['true_shape'][0]
        valid_matches_im0 = (matches_im0[:,0] >= 3) & (matches_im0[:,0] < int(W0)-3) & (matches_im0[:,1] >= 3) & (matches_im0[:,1] < int(H0)-3)
        H1, W1 = view2['true_shape'][0]
        valid_matches_im1 = (matches_im1[:,0] >= 3) & (matches_im1[:,0] < int(W1)-3) & (matches_im1[:,1] >= 3) & (matches_im1[:,1] < int(H1)-3)
        valid_matches = valid_matches_im0 & valid_matches_im1
        matches_im0, matches_im1 = matches_im0[valid_matches], matches_im1[valid_matches]

        scale_x = original_size[1] / W0.item()
        scale_y = original_size[0] / H0.item()
        for p in matches_im1: p[0]*=scale_x; p[1]*=scale_y
        for p in matches_im0: p[0]*=scale_x; p[1]*=scale_y

        depth_map = rend_depth[0]
        fx = fy = fxy.item(); cx, cy = original_size[1]/2, original_size[0]/2
        K = np.array([[fx,0,cx],[0,fy,cy],[0,0,1]], dtype=np.float32)

        predict_c2w_ini = np.linalg.inv(target_extrinsic[0].detach().cpu().numpy()).astype(np.float32)

        # backproject
        h, w = depth_map.shape
        x_coords, y_coords = np.meshgrid(np.arange(w), np.arange(h))
        x_norm = (x_coords - cx) / fx
        y_norm = (y_coords - cy) / fy
        Xc = depth_map * x_norm; Yc = depth_map * y_norm; Zc = depth_map
        pts_cam = np.vstack((Xc.flatten(), Yc.flatten(), Zc.flatten(), np.ones_like(Zc.flatten())))
        pts_w = predict_c2w_ini @ pts_cam
        scene_coords = pts_w[:3,:].reshape(3, original_size[0], original_size[1])

        pts1 = np.zeros((matches_im0.shape[0], 3), dtype=np.float32)
        for i, (x, y) in enumerate(matches_im0):
            pts1[i] = scene_coords[:, int(y), int(x)]

        pts2 = np.zeros((matches_im1.shape[0], 3), dtype=np.float32)
        for i, (x, y) in enumerate(matches_im1):
            pts2[i] = target_pointmap[:, int(y), int(x)]

        # robust scale match
        d1 = np.linalg.norm(pts1 - pts1.mean(axis=0), axis=1)
        s1 = d1[d1 < np.percentile(d1, 99)].mean()
        d2 = np.linalg.norm(pts2 - pts2.mean(axis=0), axis=1)
        s2 = d2[d2 < np.percentile(d2, 99)].mean()
        pts2 = pts2 * (s1 / s2)

        pcd1 = o3d.geometry.PointCloud(); pcd1.points = o3d.utility.Vector3dVector(pts1)
        pcd2 = o3d.geometry.PointCloud(); pcd2.points = o3d.utility.Vector3dVector(pts2)
        idxs = np.arange(pts1.shape[0])
        corres = o3d.utility.Vector2iVector(np.stack([idxs, idxs], 1))
        result = o3d.pipelines.registration.registration_ransac_based_on_correspondence(
            pcd2, pcd1, corres, 0.03,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
            ransac_n=5,
            criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(10000, 10000),
        )
        T = result.transformation.copy()
        T[:3,:3] = T[:3,:3] * (s1 / s2)
        return T, result.fitness

def generate_and_extract_glb_for_images(
    image_files: List[Image.Image],
    seed: int,
    ss_guidance_strength: float,
    ss_sampling_steps: int,
    slat_guidance_strength: float,
    slat_sampling_steps: int,
    multiimage_algo: Literal["multidiffusion","stochastic"],
    mesh_simplify: float,
    texture_size: int,
    refine: Literal["Yes","No"],
    registration_num_frames: int,
    trellis_stage1_lr: float,
    trellis_stage1_start_t: float,
    trellis_stage2_lr: float,
    trellis_stage2_start_t: float,
    out_dir: str,
    save_gaussian: bool = False
) -> Tuple[str, str, Optional[str]]:
    os.makedirs(out_dir, exist_ok=True)

    # 1) run pipeline
    outputs, coords, ss_noise = pipeline.run(
        image=image_files,
        seed=seed,
        formats=["gaussian", "mesh"],
        preprocess_image=False,
        sparse_structure_sampler_params={"steps": ss_sampling_steps, "cfg_strength": ss_guidance_strength},
        slat_sampler_params={"steps": slat_sampling_steps, "cfg_strength": slat_guidance_strength},
        mode=multiimage_algo,
    )

    # 2) optional refine (kept identical)
    if refine == "Yes" and USE_MAST3R and MAST3R_AVAILABLE:
        try:
            images, alphas = load_and_preprocess_images([(im, None) for im in image_files])
            images, alphas = images.to(device), alphas.to(device)
            with torch.no_grad():
                with torch.cuda.amp.autocast(dtype=pipeline.VGGT_dtype):
                    images_b = images[None]
                    aggregated_tokens_list, ps_idx = pipeline.VGGT_model.aggregator(images_b)
                pose_enc = pipeline.VGGT_model.camera_head(aggregated_tokens_list)[-1]
                extrinsic, intrinsic = pose_encoding_to_extri_intri(pose_enc, images_b.shape[-2:])
                point_map, point_conf = pipeline.VGGT_model.point_head(aggregated_tokens_list, images_b, ps_idx)
                del aggregated_tokens_list

                mask = (alphas[:,0,...][...,None] > 0.8)
                conf_th = np.percentile(point_conf.detach().cpu().numpy(), 50)
                conf_mask = (point_conf[0] > conf_th) & (point_conf[0] > 1e-5)
                mask = mask & conf_mask[...,None]
                pmap = point_map[0]
                pmap_clean = pmap[mask[...,0]]
                center = pmap_clean.mean(0)
                scale = np.percentile((pmap_clean - center[None]).norm(dim=-1).detach().cpu().numpy(), 98)
                outlier_mask = (pmap - center[None]).norm(dim=-1) <= scale
                final_mask = mask & outlier_mask[...,None]

                pmap_frame = (pmap - center[None,None,None]) / (2 * scale)
                pmap_frame[~final_mask[...,0]] = 127/255
                pmap_frame = pmap_frame.permute(0,3,1,2)

                images_vis = images.permute(0,2,3,1)
                images_vis[~(alphas[:,0,...][...,None] > 0.8)[...,0]] = 0.
                vggt_extrinsic = extrinsic[0]
                vggt_extrinsic = torch.cat([vggt_extrinsic, torch.tensor([[[0,0,0,1]]]).repeat(vggt_extrinsic.shape[0],1,1).to(vggt_extrinsic)], dim=1)
                vggt_intrinsic = intrinsic[0]
                vggt_intrinsic[:,:2] = vggt_intrinsic[:,:2] / 518
                vggt_extrinsic[:,:3,3] = (torch.matmul(vggt_extrinsic[:,:3,:3], center[None,:,None].float())[...,0] + vggt_extrinsic[:,:3,3]) / (2 * scale)

                pointcloud = pmap_frame.permute(0,2,3,1)[final_mask[...,0]]
                idxs = torch.randperm(pointcloud.shape[0])[:min(50000, pointcloud.shape[0])]
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(pointcloud[idxs].detach().cpu().numpy())
                cl, ind = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=3.0)
                inlier_cloud = pcd.select_by_index(ind)
                voxel_size = 1/64
                down_pcd = inlier_cloud.voxel_down_sample(voxel_size)
            torch.cuda.empty_cache()

            video_m, rend_extrinsics, rend_intrinsics = render_utils.render_multiview(outputs['gaussian'][0], num_frames=registration_num_frames)
            rend_extrinsics = torch.stack(rend_extrinsics, 0)
            rend_intrinsics = torch.stack(rend_intrinsics, 0)

            target_extrinsics = []
            target_intrinsics = []
            target_transforms, target_fitnesses = [], []

            for k in range(len(image_files)):
                images_stack = torch.stack(
                    [TF.ToTensor()(im) for im in video_m['color']] + [TF.ToTensor()(image_files[k].convert("RGB"))],
                    dim=0
                )
                with torch.no_grad():
                    with torch.cuda.amp.autocast(dtype=pipeline.VGGT_dtype):
                        agg, ps_idx = pipeline.VGGT_model.aggregator(images_stack[None].to(device))
                    pose_enc = pipeline.VGGT_model.camera_head(agg)[-1]
                extrinsic_k, intrinsic_k = pose_encoding_to_extri_intri(pose_enc, images_stack.shape[-2:])
                extrinsic_k, intrinsic_k = extrinsic_k[0], intrinsic_k[0]
                extrinsic_k = torch.cat([extrinsic_k, torch.tensor([0,0,0,1])[None,None].repeat(extrinsic_k.shape[0],1,1).to(extrinsic_k.device)], dim=1)

                target_ex, target_in = align_camera(registration_num_frames, extrinsic_k, intrinsic_k, rend_extrinsics, rend_intrinsics)
                fxy = target_in[:,0,0]
                target_in_tmp = target_in.clone()
                target_in_tmp[:,:2] = target_in_tmp[:,:2] / 518

                for i in range(3):
                    j = 0
                    rend = render_utils.render_frames(
                        outputs['gaussian'][0], target_ex, target_in_tmp,
                        {'resolution': 518, 'bg_color': (0,0,0)}, need_depth=True
                    )
                    rend_img = torch.tensor(rend['color'][j]).permute(2,0,1) / 255.0
                    rend_depth = rend['depth'][j]
                    tgt_img = images_stack[registration_num_frames:].to(target_ex.device)[j]
                    H, W = rend_img.shape[1], rend_img.shape[2]
                    rend_pil = Image.fromarray((rend_img.permute(1,2,0).detach().cpu().numpy()*255).astype(np.uint8))
                    tgt_pil  = Image.fromarray((tgt_img.permute(1,2,0).detach().cpu().numpy()*255).astype(np.uint8))

                    if i < 2:
                        target_ex[j:j+1] = refine_pose_mast3r(rend_pil, tgt_pil, (H, W), fxy[j:j+1], target_ex[j:j+1], rend_depth)
                    else:
                        T, fitness = pointcloud_registration(
                            rend_pil, tgt_pil, (H, W), fxy[j:j+1], target_ex[j:j+1],
                            rend_depth, pmap_frame[k].detach().cpu().numpy()
                        )
                        target_transforms.append(T); target_fitnesses.append(fitness)

                target_extrinsics.append(target_ex[j:j+1])
                target_intrinsics.append(target_in_tmp[j:j+1])

            target_extrinsics = torch.cat(target_extrinsics, 0)
            target_intrinsics = torch.cat(target_intrinsics, 0)

            target_fitnesses_filtered = [x for x in target_fitnesses if x < 1]
            if len(target_fitnesses_filtered) > 0:
                idx = target_fitnesses.index(max(target_fitnesses_filtered))
                T_best = target_transforms[idx]
                down_pcd_align = copy.deepcopy(down_pcd).transform(T_best)
                pcd_mesh = o3d.geometry.PointCloud()
                pcd_mesh.points = o3d.utility.Vector3dVector( coords[:,1:].detach().cpu().numpy()/64 - 0.5 )
                reg_p2p = o3d.pipelines.registration.registration_icp(
                    down_pcd_align, pcd_mesh, 0.01, np.eye(4),
                    o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=True),
                    o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=10000)
                )
                down_pcd_align_2 = copy.deepcopy(down_pcd_align).transform(reg_p2p.transformation)
                input_points = torch.tensor(np.asarray(down_pcd_align_2.points)).to(device).float()
                input_points = ((input_points + 0.5).clip(0,1) * 63).to(torch.int32)
            else:
                warnings.warn("No valid registration fitness < 1. Skipping guided refine input_points.")
                input_points = None

            outputs = pipeline.run_refine(
                image=image_files,
                ss_learning_rate=trellis_stage1_lr,
                ss_start_t=trellis_stage1_start_t,
                apperance_learning_rate=trellis_stage2_lr,
                apperance_start_t=trellis_stage2_start_t,
                extrinsics=target_extrinsics,
                intrinsics=target_intrinsics,
                ss_noise=ss_noise,
                input_points=input_points,
                coords=coords,
                seed=seed,
                formats=["mesh","gaussian"],
                sparse_structure_sampler_params={"steps": ss_sampling_steps, "cfg_strength": ss_guidance_strength},
                slat_sampler_params={"steps": slat_sampling_steps, "cfg_strength": slat_guidance_strength},
                mode=multiimage_algo,
            )
        except Exception as e:
            print(f"[Refine] Error: {e}")
    elif refine == "Yes" and not USE_MAST3R:
        print("[Refine] Skipped: MASt3R disabled (use --use_mast3r to enable).")
    elif refine == "Yes" and not MAST3R_AVAILABLE:
        print("[Refine] Skipped: MASt3R not available in this environment.")

    # 3) render preview video (mesh normal side-by-side)
    video = render_utils.render_video(outputs['gaussian'][0], num_frames=120)['color']
    video_geo = render_utils.render_video(outputs['mesh'][0], num_frames=120)['normal']
    video = [np.concatenate([video[i], video_geo[i]], axis=1) for i in range(len(video))]
    video_path = os.path.join(out_dir, 'sample.mp4')
    imageio.mimsave(video_path, video, fps=15)

    # 4) export GLB
    gs = outputs['gaussian'][0]
    mesh = outputs['mesh'][0]
    glb_path = None
    try:
        # Delay import to avoid hard dependency on nvdiffrast when only video is needed
        from trellis.utils import postprocessing_utils as _pp
        glb = _pp.to_glb(gs, mesh, simplify=mesh_simplify, texture_size=texture_size, verbose=False)
        glb_path = os.path.join(out_dir, 'sample.glb')
        glb.export(glb_path)
    except Exception as e:
        print(f"[Warn] GLB export skipped ({e}). Continuing with video only.")

    ply_path = None
    if save_gaussian:
        state = pack_state(gs, mesh)
        gs_loaded, _ = unpack_state(state)
        ply_path = os.path.join(out_dir, 'sample.ply')
        gs_loaded.save_ply(ply_path)

    torch.cuda.empty_cache()
    return video_path, glb_path, ply_path

# -----------------------------
# Main
# -----------------------------
def find_images(img_dir: str) -> List[Image.Image]:
    exts = ("*.png","*.jpg","*.jpeg","*.webp")
    files = []
    for e in exts:
        files.extend(glob.glob(os.path.join(img_dir, e)))
    files = sorted(files)
    images = []
    for fp in files:
        im = Image.open(fp)
        if im.mode not in ("RGB","RGBA"):
            im = im.convert("RGBA")
        images.append(im)
    return images

def find_images_by_patterns(img_dir: str, patterns: List[str]) -> Tuple[List[str], List[Image.Image]]:
    files: List[str] = []
    for pat in patterns:
        files.extend(glob.glob(os.path.join(img_dir, pat)))
    # stable, numeric sort if names like result_01.jpg
    def sort_key(p: str) -> Tuple[str, int, str]:
        base = os.path.basename(p)
        stem, ext = os.path.splitext(base)
        # extract trailing number if present
        num = 0
        for token in stem.split("_"):
            if token.isdigit():
                try:
                    num = int(token)
                except Exception:
                    pass
        return (os.path.dirname(p), num, base)
    files = sorted(set(files), key=sort_key)

    images: List[Image.Image] = []
    for fp in files:
        im = Image.open(fp)
        if im.mode not in ("RGB","RGBA"):
            im = im.convert("RGBA")
        images.append(im)
    return files, images
# /root/csz/public-data/CA-1M/to_inpaint/extract_complete_doubao_results_multiview/42444503
def main():
    parser = argparse.ArgumentParser("ReconViaGen headless batch")
    parser.add_argument("--scene_dir", type=str, required=True,
                        help="Root dir. In --mode by_obj: contains obj_id subfolders with selected_view/masked images. In --mode by_group_results: point to Debug/group_results_multi root.")
    parser.add_argument("--mode", type=str, choices=["by_obj","by_group_results"], default="by_group_results",
                        help="by_obj: iterate obj_id/selected_view/masked. by_group_results: iterate scene_id/*/result_*.jpg|png")
    parser.add_argument("--output_root", type=str, default=None,
                        help="Where to write outputs per obj_id (default: scene_dir)")
    parser.add_argument("--randomize_seed", action="store_true")
    parser.add_argument("--seed", type=int, default=0)

    # Stage 1/2 sampler params
    parser.add_argument("--ss_guidance_strength", type=float, default=7.5)
    parser.add_argument("--ss_sampling_steps", type=int, default=30)
    parser.add_argument("--slat_guidance_strength", type=float, default=3.0)
    parser.add_argument("--slat_sampling_steps", type=int, default=12)
    parser.add_argument("--multiimage_algo", type=str, choices=["stochastic","multidiffusion"], default="multidiffusion")

    # refine + registration
    parser.add_argument("--refine", type=str, choices=["Yes","No"], default="Yes")
    parser.add_argument("--registration_num_frames", type=int, default=30)
    parser.add_argument("--trellis_stage1_lr", type=float, default=1e-1)
    parser.add_argument("--trellis_stage1_start_t", type=float, default=0.6)
    parser.add_argument("--trellis_stage2_lr", type=float, default=1e-1)
    parser.add_argument("--trellis_stage2_start_t", type=float, default=0.6)

    # export
    parser.add_argument("--mesh_simplify", type=float, default=0.95)
    parser.add_argument("--texture_size", type=int, default=1024)
    parser.add_argument("--save_gaussian", action="store_true")
    parser.add_argument("--use_mast3r", action="store_true", help="Use MASt3R-based pose refinement (default: off)")

    # control batch
    parser.add_argument("--max_objs", type=int, default=-1, help="limit how many obj_ids to run (-1 = all)")

    args = parser.parse_args()

    global USE_MAST3R
    USE_MAST3R = bool(args.use_mast3r) and MAST3R_AVAILABLE
    if args.use_mast3r and not MAST3R_AVAILABLE:
        print("[Warn] --use_mast3r requested but MASt3R is not available; continuing without it.")

    if args.output_root is None:
        args.output_root = args.scene_dir  # not strictly used, but kept for completeness
    os.makedirs(args.output_root, exist_ok=True)

    # seed handling
    seed = get_seed(args.randomize_seed, args.seed)

    if args.mode == "by_obj":
        obj_dirs = sorted([d for d in os.listdir(args.scene_dir) if os.path.isdir(os.path.join(args.scene_dir, d))])
        if args.max_objs > 0:
            obj_dirs = obj_dirs[:args.max_objs]

        for obj_id in obj_dirs:
            obj_path = os.path.join(args.scene_dir, obj_id)
            image_dir = os.path.join(obj_path, "selected_view", "masked")
            if not os.path.isdir(image_dir):
                print(f"[Skip] {obj_id}: no directory {image_dir}")
                continue

            images_raw = find_images(image_dir)
            if len(images_raw) == 0:
                print(f"[Skip] {obj_id}: no images in {image_dir}")
                continue

            images_proc = preprocess_images(images_raw)

            out_dir = os.path.join(obj_path, "output")
            print(f"[Run] obj_id={obj_id}, {len(images_proc)} views -> {out_dir}")

            video_path, glb_path, ply_path = generate_and_extract_glb_for_images(
                image_files=images_proc,
                seed=seed,
                ss_guidance_strength=args.ss_guidance_strength,
                ss_sampling_steps=args.ss_sampling_steps,
                slat_guidance_strength=args.slat_guidance_strength,
                slat_sampling_steps=args.slat_sampling_steps,
                multiimage_algo=args.multiimage_algo,
                mesh_simplify=args.mesh_simplify,
                texture_size=args.texture_size,
                refine=args.refine,
                registration_num_frames=args.registration_num_frames,
                trellis_stage1_lr=args.trellis_stage1_lr,
                trellis_stage1_start_t=args.trellis_stage1_start_t,
                trellis_stage2_lr=args.trellis_stage2_lr,
                trellis_stage2_start_t=args.trellis_stage2_start_t,
                out_dir=out_dir,
                save_gaussian=args.save_gaussian
            )

            print(f"[Done] {obj_id} -> video: {video_path}, glb: {glb_path}" + (f", ply: {ply_path}" if ply_path else ""))
    else:  # by_group_results
        # Expect structure: scene_root/<scene_id>/<group_uuid>/result_*.jpg|png
        scene_ids = sorted([d for d in os.listdir(args.scene_dir) if os.path.isdir(os.path.join(args.scene_dir, d))])
        processed = 0
        for scene_id in scene_ids:
            scene_path = os.path.join(args.scene_dir, scene_id)
            group_dirs = sorted([g for g in os.listdir(scene_path) if os.path.isdir(os.path.join(scene_path, g))])
            for group_id in group_dirs:
                group_path = os.path.join(scene_path, group_id)
                file_list, images_raw = find_images_by_patterns(group_path, ["result_*.png", "result_*.jpg", "result_*.jpeg", "result_*.webp"])
                if len(images_raw) == 0:
                    # silently skip groups without result images
                    continue

                images_proc = preprocess_images(images_raw)
                out_dir = os.path.join(group_path, "output")
                print(f"[Run] scene={scene_id} group={group_id}, {len(images_proc)} views -> {out_dir}")

                try:
                    video_path, glb_path, ply_path = generate_and_extract_glb_for_images(
                        image_files=images_proc,
                        seed=seed,
                        ss_guidance_strength=args.ss_guidance_strength,
                        ss_sampling_steps=args.ss_sampling_steps,
                        slat_guidance_strength=args.slat_guidance_strength,
                        slat_sampling_steps=args.slat_sampling_steps,
                        multiimage_algo=args.multiimage_algo,
                        mesh_simplify=args.mesh_simplify,
                        texture_size=args.texture_size,
                        refine=args.refine,
                        registration_num_frames=args.registration_num_frames,
                        trellis_stage1_lr=args.trellis_stage1_lr,
                        trellis_stage1_start_t=args.trellis_stage1_start_t,
                        trellis_stage2_lr=args.trellis_stage2_lr,
                        trellis_stage2_start_t=args.trellis_stage2_start_t,
                        out_dir=out_dir,
                        save_gaussian=args.save_gaussian
                    )
                    print(f"[Done] scene={scene_id} group={group_id} -> video: {video_path}, glb: {glb_path}" + (f", ply: {ply_path}" if ply_path else ""))
                except Exception as e:
                    print(f"[Error] scene={scene_id} group={group_id}: {e}")
                processed += 1
                if args.max_objs > 0 and processed >= args.max_objs:
                    print(f"[Info] Reached max limit ({args.max_objs}). Stopping.")
                    return

if __name__ == "__main__":
    # heavy models init (same as your original)
    print("[Init] Loading Trellis / VGGT / BiRefNet / DreamSim / MASt3R ...")
    pipeline = TrellisVGGTTo3DPipeline.from_pretrained("Stable-X/trellis-vggt-v0-2")
    pipeline.cuda()
    pipeline.VGGT_model.cuda()
    pipeline.birefnet_model.cuda()
    pipeline.dreamsim_model.cuda()

    if USE_MAST3R:
        mast3r_model = AsymmetricMASt3R.from_pretrained(
            "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric"
        ).cuda().eval()

    main()
