from glob import glob
import os
import trimesh
import open3d as o3d
import numpy as np
from tqdm import tqdm

# /root/csz/code/Lasa1M/Debug/47332609
# 47332609
process_dir = "/root/csz/code/Lasa1M/Debug"
scene_name = "47332609"
# for scene_name in os.listdir(process_dir):

print(f"Processing {scene_name}")
scene_all = trimesh.Scene()
scene_pred = trimesh.Scene()
scene_gt = trimesh.Scene()
for obj_name in tqdm(os.listdir(f"{process_dir}/{scene_name}")):
    if (
        os.path.exists(f"{process_dir}/{scene_name}/{obj_name}/aligned.glb")
        and os.path.exists(f"{process_dir}/{scene_name}/{obj_name}/gt_pcd.ply")
    ):
        mesh = trimesh.load(f"{process_dir}/{scene_name}/{obj_name}/aligned.glb", process=False, force="mesh")
        pcd = o3d.io.read_point_cloud(f"{process_dir}/{scene_name}/{obj_name}/gt_pcd.ply")
        points = np.asarray(pcd.points)
        colors = np.asarray(pcd.colors)[:, [2,1,0]]
        point_mesh = trimesh.PointCloud(points, colors=colors)
        if len(points) == 0:
            continue
        if np.isnan(mesh.vertices).any():
            continue
        scene_all.add_geometry(mesh)
        scene_all.add_geometry(point_mesh)
        scene_pred.add_geometry(mesh)
        scene_gt.add_geometry(point_mesh)
scene_pred.export(f"{process_dir}/{scene_name}/scene_refine_aligned.glb")
scene_all.export(f"{process_dir}/{scene_name}/scene_refine_aligned_all.glb")
scene_gt.export(f"{process_dir}/{scene_name}/scene_gt.glb")
print(f"{process_dir}/{scene_name}/")


debug_scene = trimesh.load(f"{process_dir}/{scene_name}/scene_refine_aligned.glb", force="mesh")
print("vert.max", debug_scene.vertices.max())
print("vert.min", debug_scene.vertices.min())

