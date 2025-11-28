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
os.environ['GRADIO_TEMP_DIR'] = 'tmp/outputs'
os.environ["PATH"] += os.path.join(os.getcwd(), "binvox")
os.makedirs(TMP_DIR, exist_ok=True)


def load_with_mask(image_dir, mask_dir, k=None):

    files = sorted([
        f for f in os.listdir(image_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ])

    n = len(files)
    if n == 0:
        raise RuntimeError(f"No valid images found in {image_dir}")

    if k is not None and n > k:
        idxs = np.linspace(0, n - 1, k, dtype=int)
    else:
        idxs = range(n)

    imgs = []
    for i in idxs:
        fname = files[i]
        img_path = os.path.join(image_dir, fname)
        mask_path = os.path.join(mask_dir, fname)

        if not os.path.exists(mask_path):
            print(f"Mask not found for {fname}, skip.")
            continue

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        if image.size != mask.size:
            mask = mask.resize(image.size, Image.NEAREST)
        image_rgba = image.convert("RGBA")
        image_rgba.putalpha(mask)

        imgs.append((image_rgba, None))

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
            img = pipeline.preprocess_image(image, recenter=False, no_background=False)
            if img.mode == "RGBA":  
                processed_images.append(img)
                rgba_count += 1
                
    return processed_images, rgba_count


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
        confidence_mask = (point_conf[0] > 1e-5)
        mask = mask & confidence_mask[...,None]

        point_map_by_unprojection = point_map[0]   # point_map shape torch.Size([8, 518, 518, 3])
        print("point_map shape", point_map_by_unprojection.shape)
        point_map_clean = point_map_by_unprojection[mask[...,0]]

        center_point = point_map_clean.mean(0)

        scale = np.percentile((point_map_clean - center_point[None]).norm(dim=-1).cpu().numpy(), 98)
        outlier_mask = (point_map_by_unprojection - center_point[None]).norm(dim=-1) <= scale
        final_mask = mask & outlier_mask[...,None]
        
        point_map_perframe = point_map_by_unprojection 
        point_map_perframe[~final_mask[...,0]] = 127/255
        point_map_perframe = point_map_perframe.permute(0,3,1,2)

        pointcloud = point_map_perframe.permute(0,2,3,1)[final_mask[...,0]]
        idxs = torch.randperm(pointcloud.shape[0])[:min(50000, pointcloud.shape[0])]

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(pointcloud[idxs].cpu().numpy())
        _, ind = pcd.remove_statistical_outlier(nb_neighbors=30, std_ratio=3.0)
        inlier_cloud = pcd.select_by_index(ind)        
        o3d.io.write_point_cloud(os.path.join(save_dir, f"vggt_real_scale.ply"), inlier_cloud)
    
    torch.cuda.empty_cache()

    return None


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

    generate_3d(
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


