#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage: Align Scene
对场景下的所有对象进行 mesh-to-pointcloud 配准对齐，并合并到场景级别的 mesh
"""

import os
import re
import json
import copy
import numpy as np
from typing import Optional
from multiprocessing import get_context, Queue
from pipeline_utils import get_logger

# Try cupoch (GPU Open3D). If unavailable, fall back to CPU Open3D.
USE_CUPOCH = False
try:
    import open3d as o3d  # type: ignore
    USE_CUPOCH = False
except Exception:
    raise RuntimeError("Open3D is required for align_scene stage")

UUID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")

logger = get_logger("stage_align_scene")


def load_instances(instances_path):
    """Load instances from JSON file."""
    with open(instances_path, 'r') as f:
        instances = json.load(f)
    return {inst["id"]: inst for inst in instances}


def load_mesh_any(path: str) -> o3d.geometry.TriangleMesh:
    """加载 mesh，支持 glb/gltf/ply/obj 等格式"""
    ext = os.path.splitext(path)[1].lower()

    # 1) 若是 glb/gltf，先尽力走 open3d 的 read_triangle_model
    if ext in [".glb", ".gltf"]:
        try:
            read_triangle_model = getattr(o3d.io, "read_triangle_model", None)
            if callable(read_triangle_model):
                mdl = read_triangle_model(path)
                if mdl and len(mdl.meshes) > 0:
                    merged = None
                    for sub in mdl.meshes:
                        m = sub.mesh
                        if merged is None:
                            merged = o3d.geometry.TriangleMesh(m.vertices, m.triangles)
                            if m.has_vertex_normals():
                                merged.vertex_normals = m.vertex_normals
                            if m.has_vertex_colors():
                                merged.vertex_colors = m.vertex_colors
                        else:
                            merged += m
                    merged.compute_vertex_normals()
                    return merged
        except Exception:
            pass

        # 2) 用 trimesh 读取 glb/gltf
        import trimesh as tm
        scene_or_mesh = tm.load(path, force="scene")
        if isinstance(scene_or_mesh, tm.Trimesh):
            tmlist = [scene_or_mesh]
        else:
            tmlist = []
            for name, geom in scene_or_mesh.geometry.items():
                g = geom
                if hasattr(scene_or_mesh, "graph"):
                    node = [n for n in scene_or_mesh.graph.nodes_geometry if n[1] == name]
                    if node:
                        T = scene_or_mesh.graph.get(world=name)
                        g = geom.copy()
                        g.apply_transform(T)
                tmlist.append(g)

        if len(tmlist) == 0:
            raise RuntimeError(f"No mesh data in GLB/GLTF: {path}")
        tm_merged = tm.util.concatenate(tmlist) if len(tmlist) > 1 else tmlist[0]

        vertices = np.asarray(tm_merged.vertices, dtype=np.float64)
        faces = np.asarray(tm_merged.faces, dtype=np.int32)
        o3m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(vertices),
            o3d.utility.Vector3iVector(faces)
        )
        if tm_merged.visual and hasattr(tm_merged.visual, "vertex_colors"):
            vc = np.asarray(tm_merged.visual.vertex_colors, dtype=np.float64)
            if vc.shape[1] == 4:
                vc = vc[:, :3]
            if vc.max() > 1.0:
                vc = vc / 255.0
            if vc.shape[0] == vertices.shape[0]:
                o3m.vertex_colors = o3d.utility.Vector3dVector(vc)
        o3m.compute_vertex_normals()
        return o3m

    # 3) 其他格式直接用 open3d
    mesh = o3d.io.read_triangle_mesh(path)
    if mesh is None or len(mesh.triangles) == 0:
        raise RuntimeError(f"Failed to load mesh from {path}")
    return mesh


def centroid_and_radius_percentile(pcd: o3d.geometry.PointCloud, percentile=90):
    """计算点云质心和半径（使用百分位数以获得鲁棒性）"""
    pts = np.asarray(pcd.points)
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1)
    r = np.percentile(d, percentile)
    return c, float(r)


def scale_about_center(geom, scale: float, center: np.ndarray):
    """围绕中心点缩放几何体"""
    T = np.eye(4); T[:3, 3] = -center
    S = np.eye(4); S[0,0]=S[1,1]=S[2,2]=float(scale)
    Ti = np.eye(4); Ti[:3, 3] = center
    geom.transform(T); geom.transform(S); geom.transform(Ti)
    return geom


def mesh_to_points(mesh: o3d.geometry.TriangleMesh, n_points=20000) -> o3d.geometry.PointCloud:
    """从 mesh 采样点云"""
    mesh.compute_vertex_normals()
    return mesh.sample_points_poisson_disk(n_points, init_factor=5)


def preprocess_for_fpfh(pcd: o3d.geometry.PointCloud, voxel: float):
    """为 FPFH 特征计算预处理点云"""
    down = pcd.voxel_down_sample(voxel)
    r_n = voxel * 2.0
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=r_n, max_nn=30))
    r_f = voxel * 5.0
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(radius=r_f, max_nn=100)
    )
    return down, fpfh


def fast_global_reg(src_down, tgt_down, src_fpfh, tgt_fpfh, voxel):
    """执行快速全局配准（FGR）"""
    dth = voxel * 0.5
    option = o3d.pipelines.registration.FastGlobalRegistrationOption(
        maximum_correspondence_distance=dth
    )
    return o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        src_down, tgt_down, src_fpfh, tgt_fpfh, option
    )


def run_icp(src, tgt, init_T, voxel, max_iter=50000, mode="point_to_point"):
    """执行 ICP 精配准"""
    thr = voxel * 5.0
    if mode == "point_to_plane":
        if not tgt.has_normals():
            tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel*3, max_nn=50))
        est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
    else:
        est = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False)
    criteria = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iter)
    return o3d.pipelines.registration.registration_icp(src, tgt, thr, init_T, est, criteria)


def compute_oriented_bbox(vertices):
    """
    计算点云的主方向和尺寸。
    返回: center, axes (3x3矩阵，每列是一个主轴), sizes (沿三个主轴的长度)
    """
    center = vertices.mean(axis=0)
    centered = vertices - center
    
    # 使用 PCA 找到主方向
    cov = centered.T @ centered / len(vertices)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    
    # 按特征值从大到小排序（主方向）
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # 确保是右手坐标系
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1
    
    # 计算沿每个主轴的尺寸
    projected = centered @ eigenvectors
    sizes = 2 * np.std(projected, axis=0) * 3  # 使用 3-sigma 作为尺寸估计
    
    return center, eigenvectors, sizes


def find_best_axis_matching(mesh_axes, mesh_sizes, bbox_axes, bbox_sizes, pcd_points):
    """
    找到 mesh 主轴与 bbox 主轴的最佳匹配。
    策略：长对长、中对中、短对短，枚举所有对称翻转
    """
    # 1. 对 mesh 和 bbox 的轴按尺寸排序（从大到小）
    mesh_order = np.argsort(mesh_sizes)[::-1]  # [长, 中, 短] 的索引
    bbox_order = np.argsort(bbox_sizes)[::-1]
    
    # 2. 重新排列轴
    mesh_axes_sorted = mesh_axes[:, mesh_order]
    bbox_axes_sorted = bbox_axes[:, bbox_order]
    mesh_sizes_sorted = mesh_sizes[mesh_order]
    bbox_sizes_sorted = bbox_sizes[bbox_order]
    
    logger.debug("  Mesh sizes sorted (L-M-S): %s", mesh_sizes_sorted)
    logger.debug("  BBox sizes sorted (L-M-S): %s", bbox_sizes_sorted)
    
    # 3. 不使用单轴缩放，保持之前 FGR 阶段的缩放
    scale_factors = np.ones(3)
    logger.debug("  No anisotropic scaling (keeping uniform scale from FGR)")
    
    # 4. 枚举所有对称翻转（8种），找到最优的
    best_R = None
    best_score = -np.inf
    best_flip = None
    
    for flip_0 in [1, -1]:  # 最长轴方向
        for flip_1 in [1, -1]:  # 次长轴方向
            for flip_2 in [1, -1]:  # 最短轴方向
                R_test = np.zeros((3, 3))
                R_test[:, 0] = flip_0 * mesh_axes_sorted[:, 0]
                R_test[:, 1] = flip_1 * mesh_axes_sorted[:, 1]
                R_test[:, 2] = flip_2 * mesh_axes_sorted[:, 2]
                
                # 确保是右手坐标系
                if np.linalg.det(R_test) < 0:
                    continue
                
                # 计算与 bbox 主轴的对齐程度
                axis_alignment = 0.0
                for i in range(3):
                    dot = np.dot(R_test[:, i], bbox_axes_sorted[:, i])
                    axis_alignment += dot
                
                score = axis_alignment
                
                if score > best_score:
                    best_score = score
                    best_R = R_test.copy()
                    best_flip = (flip_0, flip_1, flip_2)
    
    if best_R is None:
        logger.warning("  No valid rotation found, using identity")
        return np.eye(3), np.ones(3)
    
    # 5. 计算最终旋转
    R_final = bbox_axes_sorted @ best_R.T
    
    logger.debug("  Best flip: %s, alignment score: %.4f / 3.0", best_flip, best_score)
    
    return R_final, scale_factors


def align_rotation_with_bbox(pcd, mesh, instance, current_transform):
    """
    在 FGR 之后，使用标注的 3D bbox 来调整旋转方向。
    """
    logger.info("  Applying bbox-based rotation alignment...")
    
    # 1. 应用当前变换到 mesh
    mesh_transformed = copy.deepcopy(mesh)
    mesh_transformed.transform(current_transform)
    vertices = np.asarray(mesh_transformed.vertices)
    
    # 2. 计算 mesh 的中心和主轴方向
    mesh_center, mesh_axes, mesh_sizes = compute_oriented_bbox(vertices)
    logger.debug("  Mesh center: %s, sizes: %s", mesh_center, mesh_sizes)
    
    # 3. 获取标注 bbox 的中心、旋转和尺寸
    bbox_center = np.array(instance["position"])
    bbox_R = np.array(instance["R"])
    bbox_scale = np.array(instance["scale"])
    logger.debug("  BBox center: %s, scale: %s", bbox_center, bbox_scale)
    
    # 4. 获取点云点
    pcd_points = np.asarray(pcd.points) if pcd is not None else vertices
    
    # 5. 找到最佳的轴对齐旋转
    R_align, scale_factors = find_best_axis_matching(
        mesh_axes, mesh_sizes, bbox_R, bbox_scale, pcd_points
    )
    
    # 6. 构建变换矩阵：只做旋转调整，围绕当前中心旋转
    T_rotate = np.eye(4)
    T_rotate[:3, :3] = R_align
    T_rotate[:3, 3] = mesh_center - R_align @ mesh_center
    
    # 7. 组合变换
    refined_transform = T_rotate @ current_transform
    
    logger.info("  Bbox alignment applied (rotation aligned, translation unchanged)")
    
    return refined_transform


def align_one_object(obj_id, mesh_path, pcd_path, out_dir, points=20000, icp_max_iter=50000,
                     icp_mode="point_to_point", percentile=90.0, y_up_to_z_up=False, unit_scale=1.0,
                     instance=None, fitness_threshold=0.5, max_attempts=10):
    """对单个对象执行配准（带随机重试和 bbox 对齐）"""
    os.makedirs(out_dir, exist_ok=True)
    logger.info("=" * 60)
    logger.info("🔧 [%s] Starting alignment...", obj_id)
    logger.debug("  Mesh: %s", mesh_path)
    logger.debug("  PCD:  %s", pcd_path)

    # 1) 加载 mesh 并应用预变换
    logger.info("📂 [%s] Loading mesh and point cloud...", obj_id)
    mesh_src = load_mesh_any(mesh_path)
    logger.debug("  Mesh vertices: %d, triangles: %d", len(mesh_src.vertices), len(mesh_src.triangles))
    
    pre_T = np.eye(4)
    if y_up_to_z_up and not USE_CUPOCH:
        R = o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi/2, 0, 0])
        pre_T[:3,:3] = R @ pre_T[:3,:3]
    if abs(unit_scale - 1.0) > 1e-12:
        S = np.eye(4); S[0,0]=S[1,1]=S[2,2]=unit_scale
        pre_T = S @ pre_T
    mesh_src = copy.deepcopy(mesh_src); mesh_src.transform(pre_T)

    # 采样 mesh 到点云
    logger.info("🎯 [%s] Sampling mesh to %d points...", obj_id, points)
    src_pts = mesh_to_points(mesh_src, n_points=points)

    # 2) 加载目标点云
    tgt = o3d.io.read_point_cloud(pcd_path)
    if tgt is None or len(tgt.points) == 0:
        raise RuntimeError(f"Empty target PCD: {pcd_path}")
    logger.debug("  Target PCD points: %d", len(tgt.points))

    # 3) 鲁棒尺度估计
    logger.info("📐 [%s] Estimating scale...", obj_id)
    cS, rS = centroid_and_radius_percentile(src_pts, percentile)
    cT, rT = centroid_and_radius_percentile(tgt, percentile)
    s = float(rT / max(rS, 1e-12))
    logger.info("  Scale factor: %.4f (src_radius=%.4f, tgt_radius=%.4f)", s, rS, rT)
    src_scaled = copy.deepcopy(src_pts); scale_about_center(src_scaled, s, cS)
    mesh_scaled = copy.deepcopy(mesh_src); scale_about_center(mesh_scaled, s, cS)
    
    # 4) FGR init + 随机重试机制
    voxel = rT / 50.0 if rT > 0 else 0.01
    logger.info("🔄 [%s] Starting registration with up to %d attempts (fitness threshold: %.2f)", 
                obj_id, max_attempts, fitness_threshold)
    logger.debug("  Voxel size: %.6f", voxel)
    
    best_fitness = -1.0
    best_rmse = float('inf')
    best_T_glb_to_world = None
    best_T_init = None
    
    for attempt in range(max_attempts):
        # 4.1) 应用随机旋转扰动（仅在重试时）
        if attempt > 0:
            angle_range = 30.0 * np.pi / 180.0
            random_angles = np.random.uniform(-angle_range, angle_range, 3)
            R_perturb = o3d.geometry.get_rotation_matrix_from_axis_angle(random_angles)
            
            center = np.asarray(src_scaled.points).mean(axis=0)
            T_perturb = np.eye(4)
            T_perturb[:3, :3] = R_perturb
            T_perturb[:3, 3] = center - R_perturb @ center
            
            src_scaled_perturbed = copy.deepcopy(src_scaled)
            src_scaled_perturbed.transform(T_perturb)
            mesh_scaled_perturbed = copy.deepcopy(mesh_scaled)
            mesh_scaled_perturbed.transform(T_perturb)
            logger.info("  🎲 [%s] Attempt %d/%d with random rotation (angles: [%.1f°, %.1f°, %.1f°])", 
                       obj_id, attempt + 1, max_attempts, 
                       random_angles[0]*180/np.pi, random_angles[1]*180/np.pi, random_angles[2]*180/np.pi)
        else:
            src_scaled_perturbed = src_scaled
            mesh_scaled_perturbed = mesh_scaled
            T_perturb = None
            logger.info("  🎯 [%s] Attempt %d/%d (initial, no perturbation)", obj_id, attempt + 1, max_attempts)
        
        # 4.2) FGR
        src_down, src_fpfh = preprocess_for_fpfh(src_scaled_perturbed, voxel)
        tgt_down, tgt_fpfh = preprocess_for_fpfh(tgt, voxel)
        logger.debug("    Running FGR (downsampled: src=%d, tgt=%d)...", len(src_down.points), len(tgt_down.points))
        fgr = fast_global_reg(src_down, tgt_down, src_fpfh, tgt_fpfh, voxel)
        T_fgr = fgr.transformation
        logger.debug("    FGR completed (fitness=%.4f)", fgr.fitness)
        
        # 4.3) Bbox refinement (如果有)
        if instance is not None:
            logger.debug("    Applying bbox alignment...")
            T_bbox_refined = align_rotation_with_bbox(src_scaled_perturbed, mesh_scaled_perturbed, instance, T_fgr)
            T_init = T_bbox_refined
        else:
            T_init = T_fgr
        
        # 4.4) ICP
        logger.debug("    Running ICP (mode=%s, max_iter=%d)...", icp_mode, icp_max_iter)
        icp = run_icp(src_scaled_perturbed, tgt, T_init, voxel, max_iter=icp_max_iter, mode=icp_mode)
        current_fitness = icp.fitness
        current_rmse = icp.inlier_rmse
        
        logger.info("    ✅ Result: fitness=%.4f, rmse=%.6f", current_fitness, current_rmse)
        
        # 4.5) 更新最佳结果
        if current_fitness > best_fitness:
            best_fitness = current_fitness
            best_rmse = current_rmse
            # 计算完整变换
            T_scale = np.eye(4); T_scale[0,0]=T_scale[1,1]=T_scale[2,2]=s
            if T_perturb is not None:
                best_T_glb_to_world = icp.transformation @ T_perturb @ T_scale @ pre_T
            else:
                best_T_glb_to_world = icp.transformation @ T_scale @ pre_T
            best_T_init = T_init
            logger.info("    🌟 [%s] New best! fitness=%.4f (attempt %d/%d)", obj_id, best_fitness, attempt + 1, max_attempts)
        
        # 4.6) 如果达到阈值，提前结束
        if best_fitness >= fitness_threshold:
            logger.info("  ✅ [%s] Good fitness achieved (%.4f >= %.4f), stopping at attempt %d", 
                       obj_id, best_fitness, fitness_threshold, attempt + 1)
            break
    
    # 4.7) 报告结果
    if best_fitness < fitness_threshold:
        logger.warning("⚠️  [%s] Low fitness after %d attempts: %.4f < %.4f", 
                      obj_id, max_attempts, best_fitness, fitness_threshold)
    else:
        logger.info("✅ [%s] Success: fitness=%.4f >= %.4f", obj_id, best_fitness, fitness_threshold)
    
    logger.info("📊 [%s] Final result: fitness=%.4f, rmse=%.6f, scale=%.4f", 
                obj_id, best_fitness, best_rmse, s)
    
    # 保存粗对齐结果
    logger.info("💾 [%s] Saving results...", obj_id)
    if best_T_init is not None:
        rough = copy.deepcopy(src_scaled).transform(best_T_init)
        o3d.io.write_point_cloud(os.path.join(out_dir, "aligned_rough_fgr.ply"), rough)
    
    # 使用最佳结果
    T_glb_to_world = best_T_glb_to_world
    np.save(os.path.join(out_dir, "T_glb_to_world.npy"), T_glb_to_world)
    logger.debug("  Saved transform matrix")

    # 应用变换到 mesh 并导出
    mesh_aligned = load_mesh_any(mesh_path)
    mesh_aligned.transform(T_glb_to_world)
    aligned_glb_path = os.path.join(out_dir, "aligned_mesh.glb")
    o3d.io.write_triangle_mesh(aligned_glb_path, mesh_aligned)
    logger.debug("  Saved aligned mesh: %s", aligned_glb_path)

    stats = dict(
        obj_id=obj_id,
        voxel=float(voxel),
        fitness=float(best_fitness),
        rmse=float(best_rmse),
        scale=float(s),
        T_glb_to_world=T_glb_to_world.tolist(),
        mesh_aligned=aligned_glb_path,
        original_mesh_path=mesh_path,
    )
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    logger.info("✨ [%s] COMPLETED | fitness=%.4f, rmse=%.6f", obj_id, best_fitness, best_rmse)
    logger.info("=" * 60)
    
    # 返回用于合并的信息
    return stats, {'obj_id': obj_id, 'mesh_path': mesh_path, 'transform': T_glb_to_world}


def worker_align_object(job, out_dir_base, instances_dict, points, icp_max_iter, icp_mode,
                        percentile, y_up_to_z_up, unit_scale, fitness_threshold, max_attempts, q):
    """Worker 函数：在子进程中对单个对象进行配准"""
    obj_id, mesh_path, pcd_path = job
    out_dir_obj = os.path.join(out_dir_base, obj_id)
    
    # 获取 instance 信息（如果存在）
    instance = instances_dict.get(obj_id, None) if instances_dict else None
    
    try:
        stats, mesh_info = align_one_object(
            obj_id=obj_id,
            mesh_path=mesh_path,
            pcd_path=pcd_path,
            out_dir=out_dir_obj,
            points=points,
            icp_max_iter=icp_max_iter,
            icp_mode=icp_mode,
            percentile=percentile,
            y_up_to_z_up=y_up_to_z_up,
            unit_scale=unit_scale,
            instance=instance,
            fitness_threshold=fitness_threshold,
            max_attempts=max_attempts,
        )
        q.put(("ok", stats, mesh_info))
    except Exception as e:
        import traceback
        logger.error("Worker failed for %s: %s", obj_id, str(e))
        traceback.print_exc()
        q.put(("err", obj_id, str(e)))


def discover_objects(scene_dir: str, output_subdir: str = "output", pcd_subdir: str = "pcds"):
    """发现场景下的所有对象（mesh 和 pcd）"""
    objects = []
    for name in sorted(os.listdir(scene_dir)):
        obj_dir = os.path.join(scene_dir, name)
        if not os.path.isdir(obj_dir):
            continue
        
        # 查找 mesh 文件
        mesh_path = os.path.join(obj_dir, output_subdir, "sample.glb")
        if not os.path.isfile(mesh_path):
            continue
        
        # 查找对应的点云文件
        pcd_dir = os.path.join(obj_dir, pcd_subdir)
        pcd_path = os.path.join(pcd_dir, f"{name}.ply")
        if not os.path.isfile(pcd_path):
            # 兜底：在 pcds 里找第一个 .ply
            if os.path.isdir(pcd_dir):
                cands = [os.path.join(pcd_dir, f) for f in os.listdir(pcd_dir) if f.lower().endswith(".ply")]
                if cands:
                    pcd_path = cands[0]
        
        if os.path.isfile(mesh_path) and os.path.isfile(pcd_path):
            objects.append((name, mesh_path, pcd_path))

        if len(objects) % 10 == 0:
            logger.info("Discovered %d objects so far...", len(objects))
            
    return objects


def merge_meshes(mesh_info_list, out_mesh_path):
    """
    合并多个 mesh 到场景级别的 GLB（每个物体保留为独立的 mesh node）
    
    Args:
        mesh_info_list: list of dict, 每个元素包含 'obj_id', 'mesh_path' (原始GLB路径) 和 'transform' (变换矩阵)
        out_mesh_path: 输出的合并 mesh 路径（GLB 格式）
    """
    if len(mesh_info_list) == 0:
        logger.warning("No meshes to merge")
        return
    
    logger.info("  Starting merge of %d meshes...", len(mesh_info_list))
    
    try:
        import trimesh as tm
        
        # 创建一个场景，每个物体作为一个独立的几何体
        scene = tm.Scene()
        
        for i, info in enumerate(mesh_info_list):
            obj_id = info.get('obj_id', f'object_{i}')
            mesh_path = info['mesh_path']
            transform = info['transform']
            
            try:
                # 加载原始 mesh（使用 trimesh 保留完整信息）
                tm_mesh = tm.load(mesh_path, force='mesh')
                
                # 如果是 Scene，合并所有几何体
                if isinstance(tm_mesh, tm.Scene):
                    merged = None
                    for name, geom in tm_mesh.geometry.items():
                        if hasattr(tm_mesh, "graph"):
                            node = [n for n in tm_mesh.graph.nodes_geometry if n[1] == name]
                            if node:
                                T = tm_mesh.graph.get(world=name)
                                g = geom.copy()
                                g.apply_transform(T)
                                if merged is None:
                                    merged = g
                                else:
                                    merged = tm.util.concatenate([merged, g])
                        else:
                            if merged is None:
                                merged = geom
                            else:
                                merged = tm.util.concatenate([merged, geom])
                    tm_mesh = merged
                
                # 应用变换
                if tm_mesh is not None:
                    tm_mesh.apply_transform(transform)
                    # 添加到场景中，使用 obj_id 作为名称
                    scene.add_geometry(tm_mesh, node_name=obj_id, geom_name=obj_id)
                    
                    if (i + 1) % 10 == 0:
                        logger.info("  Added %d/%d meshes to scene", i + 1, len(mesh_info_list))
                        
            except Exception as e:
                logger.warning("Failed to load mesh %s: %s", mesh_path, str(e))
                continue
        
        # 导出为 GLB
        scene.export(out_mesh_path, file_type='glb')
        logger.info("Merged scene saved to: %s (%d objects)", out_mesh_path, len(scene.geometry))
        
    except ImportError:
        logger.warning("trimesh not available, falling back to simple merge")
        # 兜底：简单合并（不保留独立物体）
        base = None
        for i, info in enumerate(mesh_info_list):
            mesh = load_mesh_any(info['mesh_path'])
            mesh.transform(info['transform'])
            if i == 0:
                base = mesh
            else:
                base += mesh
        o3d.io.write_triangle_mesh(out_mesh_path, base)
        logger.info("Merged mesh saved to: %s (simple merge)", out_mesh_path)


def run_align_scene_for_scene(
    scene_dir: str,
    out_dir_name: str = "aligned",
    output_subdir: str = "output",
    pcd_subdir: str = "pcds",
    points: int = 20000,
    icp_max_iter: int = 50000,
    icp_mode: str = "point_to_point",
    percentile: float = 90.0,
    y_up_to_z_up: bool = False,
    unit_scale: float = 1.0,
    skip_existing: bool = False,
    fitness_threshold: float = 0.5,
    max_attempts: int = 10,
    workers: int = 30,
):
    skip_existing = False
    """
    对整个场景执行配准（支持多进程并行）
    
    Args:
        scene_dir: 场景目录路径
        out_dir_name: 输出目录名称（在 scene_dir 下创建）
        output_subdir: 对象下的 mesh 输出子目录（如 output2）
        pcd_subdir: 对象下的点云子目录（如 pcds）
        points: 采样点数
        icp_max_iter: ICP 最大迭代次数
        icp_mode: ICP 模式（point_to_point 或 point_to_plane）
        percentile: 半径计算百分位数
        y_up_to_z_up: 是否进行 Y-up 到 Z-up 的转换
        unit_scale: 单位缩放
        skip_existing: 跳过已存在的输出
        fitness_threshold: fitness 阈值（提前停止重试）
        max_attempts: 最大尝试次数（随机旋转重试）
        workers: 并行worker数量（默认30）
    """
    scene_name = os.path.basename(scene_dir.rstrip('/'))
    out_dir = os.path.join(scene_dir, out_dir_name)

    
    
    # 检查是否已处理
    if skip_existing and os.path.exists(os.path.join(out_dir, "manifest.json")):
        logger.info("Scene %s already processed, skipping", scene_name)
        return
    
    os.makedirs(out_dir, exist_ok=True)
    objs_dir = os.path.join(out_dir, "objs")
    os.makedirs(objs_dir, exist_ok=True)
    
    # 加载 instances.json（如果存在）
    instances_dict = None
    instances_path = os.path.join(scene_dir, "instances.json")
    if os.path.isfile(instances_path):
        try:
            logger.info("Loading instances from %s", instances_path)
            instances_dict = load_instances(instances_path)
            logger.info("Loaded %d instances", len(instances_dict))
        except Exception as e:
            logger.warning("Failed to load instances.json: %s", str(e))
    else:
        logger.info("No instances.json found, bbox refinement will be skipped")
    
    # 发现所有对象
    objects = discover_objects(scene_dir, output_subdir=output_subdir, pcd_subdir=pcd_subdir)
    if not objects:
        logger.warning("No objects found in scene %s", scene_name)
        return
    
    logger.info("🚀 Scene [%s]: discovered %d objects, starting parallel alignment with %d workers", 
                scene_name, len(objects), workers)
    logger.info("=" * 80)
    
    # 多进程并行处理
    ctx = get_context("spawn")
    q = ctx.Queue()
    
    results = []
    mesh_info_list = []
    collected = 0
    
    import time
    start_time = time.time()
    
    procs = []
    for i, job in enumerate(objects):
        p = ctx.Process(
            target=worker_align_object,
            args=(job, objs_dir, instances_dict, points, icp_max_iter, icp_mode,
                  percentile, y_up_to_z_up, unit_scale, fitness_threshold, max_attempts, q)
        )
        p.start()
        procs.append(p)
        
        # 限制并发数，收集已完成的结果
        while len([pp for pp in procs if pp.is_alive()]) >= workers:
            try:
                result = q.get(timeout=1.0)
                collected += 1
                if result[0] == "ok":
                    stats, mesh_info = result[1], result[2]
                    results.append(stats)
                    mesh_info_list.append(mesh_info)
                    elapsed = time.time() - start_time
                    avg_time = elapsed / collected
                    eta = avg_time * (len(objects) - collected)
                    logger.info("📈 [%s] Progress: %d/%d (%.1f%%) | Avg: %.1fs/obj | ETA: %.1fmin | Latest: %s (fitness=%.3f)", 
                               scene_name, collected, len(objects), 100.0 * collected / len(objects),
                               avg_time, eta / 60.0, stats['obj_id'][:8], stats['fitness'])
                else:
                    logger.error("❌ [ERROR] %s | %s", result[1], result[2])
            except:
                pass
    
    # 收集剩余结果
    total = len(procs)
    logger.info("⏳ [%s] Collecting remaining results: %d/%d done", scene_name, collected, total)
    
    while collected < total:
        try:
            result = q.get(timeout=2.0)
            collected += 1
            if result[0] == "ok":
                stats, mesh_info = result[1], result[2]
                results.append(stats)
                mesh_info_list.append(mesh_info)
                elapsed = time.time() - start_time
                avg_time = elapsed / collected
                logger.info("📈 [%s] Progress: %d/%d (%.1f%%) | Avg: %.1fs/obj | Latest: %s (fitness=%.3f)", 
                           scene_name, collected, total, 100.0 * collected / total,
                           avg_time, stats['obj_id'][:8], stats['fitness'])
            else:
                logger.error("❌ [ERROR] %s | %s", result[1], result[2])
        except:
            # 检查是否所有进程都已结束
            alive_count = len([p for p in procs if p.is_alive()])
            if alive_count == 0:
                logger.info("✅ [%s] All processes finished, collected %d/%d results", scene_name, collected, total)
                break
            if collected % 5 == 0:  # 减少日志频率
                logger.debug("⏳ Waiting... %d processes still running, %d/%d collected", alive_count, collected, total)
    
    # 等待所有进程结束
    for p in procs:
        p.join(timeout=5.0)
    
    total_elapsed = time.time() - start_time
    logger.info("=" * 80)
    logger.info("⏱️  [%s] Total time: %.1f minutes (%.1f seconds/object)", 
                scene_name, total_elapsed / 60.0, total_elapsed / max(len(results), 1))
    
    # 统计fitness
    if results:
        fitnesses = [r['fitness'] for r in results]
        avg_fitness = sum(fitnesses) / len(fitnesses)
        high_fitness = sum(1 for f in fitnesses if f >= fitness_threshold)
        logger.info("📊 [%s] Fitness stats: avg=%.3f, high_quality=%d/%d (%.1f%%)", 
                   scene_name, avg_fitness, high_fitness, len(fitnesses), 
                   100.0 * high_fitness / len(fitnesses))
    
    # 保存清单
    logger.info("💾 [%s] Saving manifest...", scene_name)
    manifest = {
        "scene": scene_name,
        "scene_dir": scene_dir,
        "out_dir": out_dir,
        "use_cupoch": USE_CUPOCH,
        "count": len(results),
        "total_time_seconds": total_elapsed,
        "objects": results,
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("  Saved manifest with %d objects", len(results))
    
    # 合并 meshes 到场景级别（保存为 GLB）
    if mesh_info_list:
        logger.info("🔗 [%s] Merging %d meshes to scene-level GLB...", scene_name, len(mesh_info_list))
        merged_mesh_path = os.path.join(out_dir, "scene_merged_mesh.glb")
        merge_meshes(mesh_info_list, merged_mesh_path)
        logger.info("  ✅ Merged scene mesh saved: %s", merged_mesh_path)
    
    logger.info("=" * 80)
    logger.info("🎉 Scene [%s] alignment COMPLETED! Processed %d objects in %.1f minutes", 
                scene_name, len(results), total_elapsed / 60.0)
    logger.info("=" * 80)





if __name__ == "__main__":    
    obj_id = "6d42bfc2-a731-490b-bf8a-4253c9a8bbd6"
    mesh_path = "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444526/6d42bfc2-a731-490b-bf8a-4253c9a8bbd6/output/sample.glb"
    pcd_path = "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444526/6d42bfc2-a731-490b-bf8a-4253c9a8bbd6/pcds/6d42bfc2-a731-490b-bf8a-4253c9a8bbd6.ply"
    out_dir = "/root/csz/code/Lasa1M/Debug"
    align_one_object(obj_id, mesh_path, pcd_path, out_dir,max_attempts=1000)