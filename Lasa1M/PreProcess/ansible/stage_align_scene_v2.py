#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage: Align Scene (Candidates + Optimized)
在你的现有实现基础上，加入“多候选 mesh”策略，并进行关键优化：
- 支持每个对象多份 mesh 候选（如 output / output_trellis / output_trellis_imgen 等）；
- 目标点云预处理（downsample/FPFH/voxel）在 worker 级缓存，每个候选不重复计算；
- 源点云特征 per-candidate 只算一次，随机扰动时仅坐标变换；
- BBox 对齐：旋转 + 中心对齐（更稳定的初始化）；
- 多阶段 ICP（粗→中→精）+ 鲁棒核 + 可选 Colored-ICP 微调；
- 劣质全局初始化门控 & 早停；确定性随机（obj_id+候选种子）。

对外 API 基本兼容你当前脚本：
- align_one_object(...) 新增 candidate_label 和 pre_tgt 以复用目标特征；
- worker_align_object(...) 接收 (obj_id, mesh_candidates, pcd_path)；
- discover_objects(...) 返回 (obj_id, mesh_candidates, pcd_path)；
- run_align_scene_for_scene(...) 增加 mesh_patterns 参数并修复 skip_existing 覆盖问题。
"""

import os
import re
import json
import copy
import time
import shutil
import numpy as np
from typing import Optional, Dict, List, Tuple
from multiprocessing import get_context
from itertools import permutations, product
from datetime import datetime
from pipeline_utils import get_logger

# Try Open3D
USE_CUPOCH = False
try:
    import open3d as o3d  # type: ignore
except Exception as e:
    raise RuntimeError("Open3D is required for align_scene stage: %s" % str(e))

UUID_RE = re.compile(r"^[0-9a-fA-F-]{36}$")
logger = get_logger("stage_align_scene")

# ------------------------------
# Candidate mesh patterns
# ------------------------------
MESH_CANDIDATE_PATTERNS: List[Tuple[str, str]] = [
    (
        "output",
        "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/<scene_id>/<obj_id>/output/sample.glb",
    ),
    (
        "output_trellis",
        "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/<scene_id>/<obj_id>/output_trellis/sample.glb",
    ),
    (
        "output_trellis_imgen",
        "/root/csz/public-data/CA-1M/by_obj_id/extract_complete_results/<scene_id>/<obj_id>/output_trellis_imgen/model.glb",
    ),
]

TRAIN_SCENES_ROOT = "/root/csz/public-data/CA-1M/by_obj_id/train_scenes"

# ------------------------------
# Filesystem helpers
# ------------------------------

def _format_candidate_path(pattern: str, scene_id: str, obj_id: str) -> str:
    return pattern.replace("<scene_id>", scene_id).replace("<obj_id>", obj_id)


def _collect_candidate_roots(scene_id: str, patterns: Optional[List[Tuple[str, str]]] = None) -> List[str]:
    patterns = patterns or MESH_CANDIDATE_PATTERNS
    roots = set()
    for _, pattern in patterns:
        prefix = pattern.replace("<scene_id>", scene_id)
        if "<obj_id>" in prefix:
            prefix = prefix.split("<obj_id>")[0]
        roots.add(prefix.rstrip("/"))
    return sorted(roots)


def resolve_candidate_meshes(scene_id: str, obj_id: str, patterns: Optional[List[Tuple[str, str]]] = None) -> List[Dict[str, str]]:
    patterns = patterns or MESH_CANDIDATE_PATTERNS
    candidates: List[Dict[str, str]] = []
    for label, pattern in patterns:
        mesh_path = _format_candidate_path(pattern, scene_id, obj_id)
        if os.path.isfile(mesh_path):
            candidates.append({"label": label, "path": mesh_path})
    return candidates


def _latest_ply_in_dir(pcd_dir: str) -> Optional[str]:
    ply_candidates = [
        os.path.join(pcd_dir, f)
        for f in os.listdir(pcd_dir)
        if f.lower().endswith(".ply")
    ]
    if not ply_candidates:
        return None
    ply_candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return ply_candidates[0]


def find_pcd_path_for_object(scene_id: str, obj_id: str, scene_dir: str, candidate_roots: List[str], pcd_subdir: str = "pcds") -> Optional[str]:
    """Prefer `<obj_id>.ply`, else latest *.ply by mtime across candidate roots and scene_dir."""
    search_dirs: List[str] = []
    seen: set = set()

    def _append(path: str):
        path = path.rstrip("/")
        if path and path not in seen and os.path.isdir(path):
            seen.add(path)
            search_dirs.append(path)

    if scene_dir:
        _append(os.path.join(scene_dir, obj_id, pcd_subdir))

    for root in candidate_roots:
        _append(os.path.join(root, obj_id, pcd_subdir))

    # Priority 1: exact name
    for pcd_dir in search_dirs:
        p = os.path.join(pcd_dir, f"{obj_id}.ply")
        if os.path.isfile(p):
            return p

    # Priority 2: latest by mtime
    latest = None
    latest_mtime = -1.0
    for pcd_dir in search_dirs:
        cand = _latest_ply_in_dir(pcd_dir)
        if cand is not None:
            mtime = os.path.getmtime(cand)
            if mtime > latest_mtime:
                latest, latest_mtime = cand, mtime
    return latest

# ------------------------------
# Instances JSON
# ------------------------------

def load_instances(instances_path: str) -> Dict[str, dict]:
    with open(instances_path, 'r') as f:
        instances = json.load(f)
    return {inst["id"]: inst for inst in instances}

# ------------------------------
# Geometry I/O & utilities
# ------------------------------

def load_mesh_any(path: str) -> o3d.geometry.TriangleMesh:
    ext = os.path.splitext(path)[1].lower()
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
                        g = geom.copy(); g.apply_transform(T)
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
        o3m.compute_vertex_normals();
        return o3m
    mesh = o3d.io.read_triangle_mesh(path)
    if mesh is None or len(mesh.triangles) == 0:
        raise RuntimeError(f"Failed to load mesh from {path}")
    return mesh


def centroid_and_radius_percentile(pcd: o3d.geometry.PointCloud, percentile=90):
    pts = np.asarray(pcd.points)
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1)
    r = np.percentile(d, percentile)
    return c, float(r)


def scale_about_center(geom, scale: float, center: np.ndarray):
    T = np.eye(4); T[:3, 3] = -center
    S = np.eye(4); S[0,0]=S[1,1]=S[2,2]=float(scale)
    Ti = np.eye(4); Ti[:3, 3] = center
    geom.transform(T); geom.transform(S); geom.transform(Ti)
    return geom


def mesh_to_points(mesh: o3d.geometry.TriangleMesh, n_points=20000) -> o3d.geometry.PointCloud:
    mesh.compute_vertex_normals()
    return mesh.sample_points_poisson_disk(n_points, init_factor=5)


def preprocess_for_fpfh(pcd: o3d.geometry.PointCloud, voxel: float):
    down = pcd.voxel_down_sample(voxel)
    r_n = voxel * 2.0
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=r_n, max_nn=30))
    r_f = voxel * 5.0
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down, o3d.geometry.KDTreeSearchParamHybrid(radius=r_f, max_nn=100)
    )
    return down, fpfh


def fast_global_reg(src_down, tgt_down, src_fpfh, tgt_fpfh, voxel):
    dth = voxel * 0.5
    option = o3d.pipelines.registration.FastGlobalRegistrationOption(
        maximum_correspondence_distance=dth
    )
    return o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        src_down, tgt_down, src_fpfh, tgt_fpfh, option
    )

# ------------------------------
# Multi-stage / robust ICP
# ------------------------------

def _try_set_robust_kernel(est, sigma):
    try:
        rk = o3d.pipelines.registration.RobustKernel(
            o3d.pipelines.registration.RobustKernelType.Tukey, sigma
        )
        est.with_robust_kernel = True
        est.robust_kernel = rk
    except Exception:
        pass


def staged_icp(src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud, init_T: np.ndarray, base_radius: float) -> np.ndarray:
    stages = [
        dict(dist=0.10*base_radius, it=60,  est='point_to_point',  with_scaling=True),
        dict(dist=0.05*base_radius, it=40,  est='generalized'),
        dict(dist=0.02*base_radius, it=30,  est='point_to_plane')
    ]
    T = init_T.copy()
    for s in stages:
        if s['est'] == 'point_to_plane' and not tgt.has_normals():
            tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=base_radius*0.06, max_nn=50))
        if s['est'] == 'generalized':
            est = o3d.pipelines.registration.TransformationEstimationForGeneralizedICP()
        elif s['est'] == 'point_to_plane':
            est = o3d.pipelines.registration.TransformationEstimationPointToPlane()
        else:
            est = o3d.pipelines.registration.TransformationEstimationPointToPoint(
                with_scaling=s.get('with_scaling', False)
            )
        _try_set_robust_kernel(est, s['dist']*0.5)
        crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=s['it'])
        reg = o3d.pipelines.registration.registration_icp(src, tgt, s['dist'], T, est, crit)
        T = reg.transformation
    return T


def colored_icp_optional(src: o3d.geometry.PointCloud, tgt: o3d.geometry.PointCloud, init_T: np.ndarray, max_dist: float) -> Optional[np.ndarray]:
    if not (src.has_colors() and tgt.has_colors()):
        return None
    try:
        est = o3d.pipelines.registration.TransformationEstimationForColoredICP()
        crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=30)
        reg = o3d.pipelines.registration.registration_colored_icp(src, tgt, max_dist, init_T, est, crit)
        return reg.transformation
    except Exception:
        return None

# ------------------------------
# BBox alignment (rotation + center align; 48 combos)
# ------------------------------

def compute_oriented_bbox(vertices):
    center = vertices.mean(axis=0)
    centered = vertices - center
    cov = centered.T @ centered / len(vertices)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx = eigenvalues.argsort()[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    if np.linalg.det(eigenvectors) < 0:
        eigenvectors[:, 2] *= -1
    projected = centered @ eigenvectors
    sizes = 2 * np.std(projected, axis=0) * 3
    return center, eigenvectors, sizes


def best_axis_48(mesh_axes, mesh_sizes, bbox_axes, bbox_sizes):
    idx_m = np.argsort(mesh_sizes)[::-1]
    idx_b = np.argsort(bbox_sizes)[::-1]
    A = mesh_axes[:, idx_m]
    B = bbox_axes[:, idx_b]
    best_score, best_R = -1.0, None
    for perm in permutations(range(3)):
        for flips in product([1, -1], repeat=3):
            Rm = A[:, list(perm)] @ np.diag(flips)
            if np.linalg.det(Rm) < 0:
                continue
            score = sum(abs(np.dot(Rm[:, i], B[:, i])) for i in range(3))
            if score > best_score:
                best_score, best_R = score, B @ Rm.T
    if best_R is None:
        return np.eye(3)
    return best_R


def align_rotation_with_bbox(pcd, mesh, instance, current_transform):
    logger.info("  Applying bbox-based orientation & center alignment...")
    mesh_t = copy.deepcopy(mesh)
    mesh_t.transform(current_transform)
    vertices = np.asarray(mesh_t.vertices)

    mesh_center, mesh_axes, mesh_sizes = compute_oriented_bbox(vertices)
    bbox_center = np.array(instance["position"])  # world
    bbox_R = np.array(instance["R"])             # 3x3
    bbox_scale = np.array(instance["scale"])      # lengths along axes

    R_align = best_axis_48(mesh_axes, mesh_sizes, bbox_R, bbox_scale)

    # rotate around current center
    T_rot = np.eye(4); T_rot[:3, :3] = R_align; T_rot[:3, 3] = mesh_center - R_align @ mesh_center
    # then center align
    T_center = np.eye(4); T_center[:3, 3] = bbox_center - mesh_center
    refined = T_center @ T_rot @ current_transform
    return refined

# ------------------------------
# Core alignment per object & candidate
# ------------------------------

def align_one_object(
    obj_id: str,
    mesh_path: str,
    pcd_path: str,
    out_dir: str,
    points: int = 20000,
    icp_max_iter: int = 50000,
    icp_mode: str = "point_to_point",
    percentile: float = 90.0,
    y_up_to_z_up: bool = False,
    unit_scale: float = 1.0,
    instance: Optional[dict] = None,
    fitness_threshold: float = 0.5,
    max_attempts: int = 10,
    candidate_label: str = "default",
    pre_tgt: Optional[Tuple[o3d.geometry.PointCloud, o3d.geometry.PointCloud, o3d.pipelines.registration.Feature, float, float]] = None,
    use_staged_icp: bool = True,
    use_colored_icp: bool = False,
):
    os.makedirs(out_dir, exist_ok=True)
    logger.info("=" * 60)
    logger.info("🔧 [%s|%s] Starting alignment...", obj_id, candidate_label)
    logger.debug("  Mesh[%s]: %s", candidate_label, mesh_path)
    logger.debug("  PCD:        %s", pcd_path)

    # deterministic RNG per (obj_id, candidate)
    seed = (abs(hash((obj_id, candidate_label))) % (2**32))
    rng = np.random.default_rng(seed)

    # 1) load mesh & pre-transform
    mesh_src = load_mesh_any(mesh_path)
    pre_T = np.eye(4)
    if y_up_to_z_up and not USE_CUPOCH:
        R = o3d.geometry.get_rotation_matrix_from_axis_angle([np.pi/2, 0, 0])
        pre_T[:3,:3] = R @ pre_T[:3,:3]
    if abs(unit_scale - 1.0) > 1e-12:
        S = np.eye(4); S[0,0]=S[1,1]=S[2,2]=unit_scale
        pre_T = S @ pre_T
    mesh_src = copy.deepcopy(mesh_src); mesh_src.transform(pre_T)

    # sample mesh → src cloud (start with moderate number)
    sample_points = max(8000, min(points, 20000))
    src_pts = mesh_to_points(mesh_src, n_points=sample_points)

    # 2) target preprocessing (reuse if provided)
    if pre_tgt is not None:
        tgt, tgt_down, tgt_fpfh, voxel, rT = pre_tgt
    else:
        tgt = o3d.io.read_point_cloud(pcd_path)
        if tgt is None or len(tgt.points) == 0:
            raise RuntimeError(f"Empty target PCD: {pcd_path}")
        bbox = tgt.get_axis_aligned_bounding_box()
        diag = np.linalg.norm(bbox.get_max_bound() - bbox.get_min_bound())
        voxel = float(np.clip(diag/50.0, 0.002, 0.02))
        # light denoise
        try:
            tgt, _ = tgt.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        except Exception:
            pass
        tgt_down, tgt_fpfh = preprocess_for_fpfh(tgt, voxel)
        _, rT = centroid_and_radius_percentile(tgt, percentile)

    logger.debug("  Target PCD points: %d (down=%d, voxel=%.4f)", len(tgt.points), len(tgt_down.points), voxel)

    # 3) robust scale estimate
    cS, rS = centroid_and_radius_percentile(src_pts, percentile)
    cT, _ = centroid_and_radius_percentile(tgt, percentile)
    s = float(rT / max(rS, 1e-12))
    src_scaled = copy.deepcopy(src_pts); scale_about_center(src_scaled, s, cS)
    mesh_scaled = copy.deepcopy(mesh_src); scale_about_center(mesh_scaled, s, cS)

    # 4) precompute source features once per candidate
    src_down_base, src_fpfh = preprocess_for_fpfh(src_scaled, voxel)

    # thresholds
    icp_thr_coarse = max(3*voxel, 0.02*rT)

    best_fitness = -1.0
    best_rmse = float('inf')
    best_T_glb_to_world = None
    best_T_init = None

    improvement_patience = 2
    no_improve_rounds = 0

    for attempt in range(max_attempts):
        # perturbation (except first)
        if attempt > 0:
            angle_range = 30.0 * np.pi / 180.0
            random_angles = rng.uniform(-angle_range, angle_range, 3)
            R_perturb = o3d.geometry.get_rotation_matrix_from_axis_angle(random_angles)
            center = np.asarray(src_scaled.points).mean(axis=0)
            T_perturb = np.eye(4); T_perturb[:3, :3] = R_perturb; T_perturb[:3, 3] = center - R_perturb @ center
            src_scaled_try = copy.deepcopy(src_scaled); src_scaled_try.transform(T_perturb)
            mesh_scaled_try = copy.deepcopy(mesh_scaled); mesh_scaled_try.transform(T_perturb)
            src_down_try = copy.deepcopy(src_down_base); src_down_try.transform(T_perturb)
            logger.info("  🎲 [%s|%s] Attempt %d/%d (deg: %.1f, %.1f, %.1f)", obj_id, candidate_label, attempt+1, max_attempts, *(random_angles*180/np.pi))
        else:
            T_perturb = None
            src_scaled_try = src_scaled
            mesh_scaled_try = mesh_scaled
            src_down_try = src_down_base
            logger.info("  🎯 [%s|%s] Attempt %d/%d (initial)", obj_id, candidate_label, attempt+1, max_attempts)

        # FGR
        fgr = fast_global_reg(src_down_try, tgt_down, src_fpfh, tgt_fpfh, voxel)
        T_global = fgr.transformation
        fit_global = float(fgr.fitness or 0.0)

        # gate poor global init
        if fit_global < 0.02:
            logger.info("    Global fitness too low (%.4f), skip ICP this attempt", fit_global)
            continue

        # bbox refinement (rotation + center)
        if instance is not None:
            T_init = align_rotation_with_bbox(src_scaled_try, mesh_scaled_try, instance, T_global)
        else:
            T_init = T_global

        # ICP strategy
        if use_staged_icp:
            T_icp = staged_icp(src_scaled_try, tgt, T_init, base_radius=rT)
        else:
            # fallback single-phase ICP (kept for compatibility)
            est = o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False)
            crit = o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=icp_max_iter)
            reg = o3d.pipelines.registration.registration_icp(src_scaled_try, tgt, icp_thr_coarse, T_init, est, crit)
            T_icp = reg.transformation

        # optional colored ICP
        if use_colored_icp:
            T_col = colored_icp_optional(src_scaled_try, tgt, T_icp, max_dist=icp_thr_coarse)
            if T_col is not None:
                T_final = T_col
            else:
                T_final = T_icp
        else:
            T_final = T_icp

        # evaluate
        est_eval = o3d.pipelines.registration.evaluate_registration(src_scaled_try, tgt, icp_thr_coarse, T_final)
        current_fitness = float(est_eval.fitness or 0.0)
        current_rmse = float(est_eval.inlier_rmse or np.inf)
        logger.info("    ✅ Result: fitness=%.4f, rmse=%.6f", current_fitness, current_rmse)

        # compose GLB→world
        T_scale = np.eye(4); T_scale[0,0]=T_scale[1,1]=T_scale[2,2]=s
        if T_perturb is not None:
            T_glb_to_world = T_final @ T_perturb @ T_scale @ pre_T
        else:
            T_glb_to_world = T_final @ T_scale @ pre_T

        # update best
        improved = False
        if current_fitness > best_fitness + 1e-6 or (abs(current_fitness - best_fitness) < 1e-6 and current_rmse < best_rmse):
            best_fitness = current_fitness
            best_rmse = current_rmse
            best_T_glb_to_world = T_glb_to_world
            best_T_init = T_init
            improved = True
            logger.info("    🌟 [%s|%s] New best! fitness=%.4f (attempt %d/%d)", obj_id, candidate_label, current_fitness, attempt+1, max_attempts)

        if best_fitness >= fitness_threshold:
            logger.info("  ✅ [%s|%s] Reached fitness %.4f ≥ %.4f, early stop", obj_id, candidate_label, best_fitness, fitness_threshold)
            break

        if not improved:
            no_improve_rounds += 1
            if no_improve_rounds >= improvement_patience:
                logger.info("  ⏹️  [%s|%s] No improvement for %d rounds, early stop", obj_id, candidate_label, improvement_patience)
                break
        else:
            no_improve_rounds = 0

    if best_T_glb_to_world is None:
        # fallback to global
        best_T_glb_to_world = T_global @ (T_perturb if T_perturb is not None else np.eye(4)) @ np.eye(4) @ pre_T
        logger.warning("⚠️  [%s|%s] No successful ICP; falling back to global init", obj_id, candidate_label)

    # save rough init
    if best_T_init is not None:
        rough = copy.deepcopy(src_scaled)
        rough.transform(best_T_init)
        o3d.io.write_point_cloud(os.path.join(out_dir, "aligned_rough_fgr.ply"), rough)

    # save final
    np.save(os.path.join(out_dir, "T_glb_to_world.npy"), best_T_glb_to_world)
    mesh_aligned = load_mesh_any(mesh_path)
    mesh_aligned.transform(best_T_glb_to_world)
    aligned_glb_path = os.path.join(out_dir, "aligned_mesh.glb")
    o3d.io.write_triangle_mesh(aligned_glb_path, mesh_aligned)

    stats = dict(
        obj_id=obj_id,
        voxel=float(voxel),
        fitness=float(best_fitness),
        rmse=float(best_rmse),
        scale=float(s),
        T_glb_to_world=best_T_glb_to_world.tolist(),
        mesh_aligned=aligned_glb_path,
        original_mesh_path=mesh_path,
        mesh_candidate_label=candidate_label,
        mesh_candidate_path=mesh_path,
        target_pcd_path=pcd_path,
        seed=int(seed),
    )
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    logger.info("✨ [%s|%s] COMPLETED | fitness=%.4f, rmse=%.6f", obj_id, candidate_label, stats['fitness'], stats['rmse'])
    logger.info("=" * 60)

    return stats, {
        'obj_id': obj_id,
        'mesh_path': mesh_path,
        'transform': best_T_glb_to_world,
        'mesh_candidate_label': candidate_label,
    }

# ------------------------------
# Worker (per object; iterates candidates)
# ------------------------------

def worker_align_object(job, out_dir_base, instances_dict, points, icp_max_iter, icp_mode,
                        percentile, y_up_to_z_up, unit_scale, fitness_threshold, max_attempts, q,
                        use_staged_icp=True, use_colored_icp=False):
    obj_id, mesh_candidates, pcd_path = job
    out_dir_obj = os.path.join(out_dir_base, obj_id)
    os.makedirs(out_dir_obj, exist_ok=True)

    if not mesh_candidates:
        logger.error("No mesh candidates available for %s", obj_id)
        q.put(("err", obj_id, "no mesh candidates available"))
        return

    # instance (if any)
    instance = instances_dict.get(obj_id, None) if instances_dict else None

    # Preprocess target ONCE per object
    try:
        tgt_full = o3d.io.read_point_cloud(pcd_path)
        if tgt_full is None or len(tgt_full.points) == 0:
            raise RuntimeError(f"Empty target PCD: {pcd_path}")
        bbox = tgt_full.get_axis_aligned_bounding_box()
        diag = np.linalg.norm(bbox.get_max_bound() - bbox.get_min_bound())
        voxel = float(np.clip(diag/50.0, 0.002, 0.02))
        try:
            tgt_full, _ = tgt_full.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
        except Exception:
            pass
        tgt_down, tgt_fpfh = preprocess_for_fpfh(tgt_full, voxel)
        _, rT = centroid_and_radius_percentile(tgt_full, percentile)
        pre_tgt = (tgt_full, tgt_down, tgt_fpfh, voxel, rT)
    except Exception as e:
        logger.error("Target preprocessing failed for %s: %s", obj_id, str(e))
        q.put(("err", obj_id, f"target preprocessing failed: {e}"))
        return

    candidate_results: List[Dict[str, object]] = []
    best_result = None  # (stats, mesh_info, candidate_out_dir)

    for cand in mesh_candidates:
        label = cand["label"]
        mesh_path = cand["path"]
        candidate_out_dir = os.path.join(out_dir_obj, label)

        try:
            stats, mesh_info = align_one_object(
                obj_id=obj_id,
                mesh_path=mesh_path,
                pcd_path=pcd_path,
                out_dir=candidate_out_dir,
                points=points,
                icp_max_iter=icp_max_iter,
                icp_mode=icp_mode,
                percentile=percentile,
                y_up_to_z_up=y_up_to_z_up,
                unit_scale=unit_scale,
                instance=instance,
                fitness_threshold=fitness_threshold,
                max_attempts=max_attempts,
                candidate_label=label,
                pre_tgt=pre_tgt,
                use_staged_icp=use_staged_icp,
                use_colored_icp=use_colored_icp,
            )
            candidate_results.append(copy.deepcopy(stats))

            if best_result is None:
                best_result = (stats, mesh_info, candidate_out_dir)
            else:
                best_stats = best_result[0]
                if (stats["fitness"] > best_stats["fitness"] + 1e-6) or (
                    abs(stats["fitness"] - best_stats["fitness"]) < 1e-6 and stats["rmse"] < best_stats["rmse"]
                ):
                    best_result = (stats, mesh_info, candidate_out_dir)
        except Exception as e:
            import traceback
            logger.error("Worker candidate %s failed for %s: %s", label, obj_id, str(e))
            traceback.print_exc()
            continue

    if best_result is None:
        msg = f"All {len(mesh_candidates)} mesh candidates failed"
        logger.error("[%s] %s", obj_id, msg)
        q.put(("err", obj_id, msg))
        return

    best_stats, best_mesh_info, best_dir = best_result

    # copy the best outputs to object root
    for fname in ["aligned_mesh.glb", "T_glb_to_world.npy", "aligned_rough_fgr.ply"]:
        src = os.path.join(best_dir, fname)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(out_dir_obj, fname))

    # write per-object summary
    summary_stats = copy.deepcopy(best_stats)
    summary_stats["mesh_aligned"] = os.path.join(out_dir_obj, "aligned_mesh.glb")
    summary_stats["mesh_candidate_out_dir"] = best_dir
    summary_stats["mesh_candidates_checked"] = [
        {
            "mesh_candidate_label": s.get("mesh_candidate_label"),
            "mesh_candidate_path": s.get("mesh_candidate_path"),
            "mesh_aligned": s.get("mesh_aligned"),
            "fitness": s.get("fitness"),
            "rmse": s.get("rmse"),
        }
        for s in candidate_results
    ]
    summary_stats["target_pcd_path"] = pcd_path

    with open(os.path.join(out_dir_obj, "stats.json"), "w") as f:
        json.dump(summary_stats, f, indent=2)

    best_choice = {
        "obj_id": obj_id,
        "best_candidate_label": best_stats["mesh_candidate_label"],
        "best_candidate_path": best_stats["mesh_candidate_path"],
        "best_candidate_out_dir": best_dir,
        "candidates": [c["label"] for c in mesh_candidates],
    }
    with open(os.path.join(out_dir_obj, "best_candidate.json"), "w") as f:
        json.dump(best_choice, f, indent=2)

    mesh_info_final = copy.deepcopy(best_mesh_info)
    mesh_info_final["mesh_candidate_label"] = best_stats["mesh_candidate_label"]
    mesh_info_final["mesh_candidate_path"] = best_stats["mesh_candidate_path"]

    q.put(("ok", summary_stats, mesh_info_final))

# ------------------------------
# Discovery (objects with candidates)
# ------------------------------

def discover_objects(
    scene_dir: str,
    output_subdir: str = "output",
    pcd_subdir: str = "pcds",
    mesh_patterns: Optional[List[Tuple[str, str]]] = None,
):
    scene_dir = scene_dir.rstrip("/")
    scene_id = os.path.basename(scene_dir)
    patterns = mesh_patterns or MESH_CANDIDATE_PATTERNS

    candidate_roots = set(_collect_candidate_roots(scene_id, patterns))
    candidate_roots.add(scene_dir)

    object_ids = set()
    for root in candidate_roots:
        if not root or not os.path.isdir(root):
            continue
        for name in os.listdir(root):
            obj_path = os.path.join(root, name)
            if os.path.isdir(obj_path):
                object_ids.add(name)

    objects = []
    for idx, obj_id in enumerate(sorted(object_ids)):
        mesh_candidates = resolve_candidate_meshes(scene_id, obj_id, patterns)
        if not mesh_candidates:
            continue
        pcd_path = find_pcd_path_for_object(scene_id, obj_id, scene_dir, sorted(candidate_roots), pcd_subdir)
        if pcd_path is None:
            logger.warning("Skipping %s - no point cloud found", obj_id)
            continue
        objects.append((obj_id, mesh_candidates, pcd_path))
        if (idx + 1) % 10 == 0:
            logger.info("Discovered %d/%d objects so far...", len(objects), len(object_ids))
    logger.info("Discovered %d valid objects (scene %s)", len(objects), scene_id)
    return objects

# ------------------------------
# Merge to scene-level GLB
# ------------------------------

def merge_meshes(mesh_info_list, out_mesh_path):
    if len(mesh_info_list) == 0:
        logger.warning("No meshes to merge")
        return
    logger.info("  Starting merge of %d meshes...", len(mesh_info_list))
    try:
        import trimesh as tm
        scene = tm.Scene()
        for i, info in enumerate(mesh_info_list):
            obj_id = info.get('obj_id', f'object_{i}')
            mesh_path = info['mesh_path']
            transform = info['transform']
            try:
                tm_mesh = tm.load(mesh_path, force='mesh')
                if isinstance(tm_mesh, tm.Scene):
                    merged = None
                    for name, geom in tm_mesh.geometry.items():
                        if hasattr(tm_mesh, "graph"):
                            node = [n for n in tm_mesh.graph.nodes_geometry if n[1] == name]
                            if node:
                                T = tm_mesh.graph.get(world=name)
                                g = geom.copy(); g.apply_transform(T)
                                merged = g if merged is None else tm.util.concatenate([merged, g])
                        else:
                            merged = geom if merged is None else tm.util.concatenate([merged, geom])
                    tm_mesh = merged
                if tm_mesh is not None:
                    tm_mesh.apply_transform(transform)
                    scene.add_geometry(tm_mesh, node_name=obj_id, geom_name=obj_id)
                    if (i + 1) % 10 == 0:
                        logger.info("  Added %d/%d meshes to scene", i + 1, len(mesh_info_list))
            except Exception as e:
                logger.warning("Failed to load mesh %s: %s", mesh_path, str(e))
                continue
        scene.export(out_mesh_path, file_type='glb')
        logger.info("Merged scene saved to: %s (%d objects)", out_mesh_path, len(scene.geometry))
    except ImportError:
        logger.warning("trimesh not available, falling back to simple merge")
        base = None
        for i, info in enumerate(mesh_info_list):
            mesh = load_mesh_any(info['mesh_path'])
            mesh.transform(info['transform'])
            if i == 0:
                base = mesh
            else:
                base += mesh
        o3d.io.write_triangle_mesh(out_mesh_path, base)
        logger.info("Merged mesh saved to: %s (simple merge)")

# ------------------------------
# Scene driver
# ------------------------------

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
    mesh_patterns: Optional[List[Tuple[str, str]]] = None,
    use_staged_icp: bool = True,
    use_colored_icp: bool = False,
):
    """对整个场景执行配准（支持多进程、多候选）"""
    scene_dir = scene_dir.rstrip('/')
    scene_name = os.path.basename(scene_dir)
    # route outputs to canonical root (train_scenes/<scene>)
    output_root = os.path.join(TRAIN_SCENES_ROOT, scene_name)
    os.makedirs(output_root, exist_ok=True)
    out_dir = os.path.join(output_root, out_dir_name)
    if os.path.abspath(os.path.join(scene_dir, out_dir_name)) != os.path.abspath(out_dir):
        logger.info("Output directory routed to canonical train_scenes path: %s", out_dir)

    if skip_existing and os.path.exists(os.path.join(out_dir, "manifest.json")):
        logger.info("Scene %s already processed, skipping", scene_name)
        return

    os.makedirs(out_dir, exist_ok=True)
    objs_dir = os.path.join(out_dir, "objs"); os.makedirs(objs_dir, exist_ok=True)

    # instances.json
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

    # discover with candidates
    objects = discover_objects(scene_dir, output_subdir=output_subdir, pcd_subdir=pcd_subdir, mesh_patterns=mesh_patterns or MESH_CANDIDATE_PATTERNS)
    if not objects:
        logger.warning("No objects found in scene %s", scene_name)
        return

    logger.info("🚀 Scene [%s]: discovered %d objects, starting parallel alignment with %d workers", scene_name, len(objects), workers)
    logger.info("=" * 80)

    ctx = get_context("spawn")
    q = ctx.Queue()

    results: List[dict] = []
    mesh_info_list: List[dict] = []
    collected = 0
    start_time = time.time()

    procs = []
    for i, job in enumerate(objects):
        p = ctx.Process(
            target=worker_align_object,
            args=(job, objs_dir, instances_dict, points, icp_max_iter, icp_mode,
                  percentile, y_up_to_z_up, unit_scale, fitness_threshold, max_attempts, q, use_staged_icp, use_colored_icp)
        )
        p.start(); procs.append(p)
        # limit concurrency
        while len([pp for pp in procs if pp.is_alive()]) >= workers:
            try:
                result = q.get(timeout=1.0)
                collected += 1
                if result[0] == "ok":
                    stats, mesh_info = result[1], result[2]
                    results.append(stats); mesh_info_list.append(mesh_info)
                    elapsed = time.time() - start_time
                    avg_time = elapsed / collected
                    eta = avg_time * (len(objects) - collected)
                    latest_tag = f"{stats['obj_id'][:8]}[{stats.get('mesh_candidate_label', '?')}]"
                    logger.info("📈 [%s] Progress: %d/%d (%.1f%%) | Avg: %.1fs/obj | ETA: %.1fmin | Latest: %s (fitness=%.3f)",
                                scene_name, collected, len(objects), 100.0*collected/len(objects), avg_time, eta/60.0, latest_tag, stats['fitness'])
                else:
                    logger.error("❌ [ERROR] %s | %s", result[1], result[2])
            except Exception:
                pass

    # collect remaining
    total = len(procs)
    logger.info("⏳ [%s] Collecting remaining results: %d/%d done", scene_name, collected, total)
    while collected < total:
        try:
            result = q.get(timeout=2.0)
            collected += 1
            if result[0] == "ok":
                stats, mesh_info = result[1], result[2]
                results.append(stats); mesh_info_list.append(mesh_info)
                elapsed = time.time() - start_time
                avg_time = elapsed / collected
                latest_tag = f"{stats['obj_id'][:8]}[{stats.get('mesh_candidate_label', '?')}]"
                logger.info("📈 [%s] Progress: %d/%d (%.1f%%) | Avg: %.1fs/obj | Latest: %s (fitness=%.3f)",
                            scene_name, collected, total, 100.0*collected/total, avg_time, latest_tag, stats['fitness'])
            else:
                logger.error("❌ [ERROR] %s | %s", result[1], result[2])
        except Exception:
            alive_count = len([p for p in procs if p.is_alive()])
            if alive_count == 0:
                logger.info("✅ [%s] All processes finished, collected %d/%d results", scene_name, collected, total)
                break

    for p in procs:
        p.join(timeout=5.0)

    total_elapsed = time.time() - start_time
    logger.info("=" * 80)
    logger.info("⏱️  [%s] Total time: %.1f minutes (%.1f seconds/object)", scene_name, total_elapsed/60.0, total_elapsed/max(len(results),1))

    if results:
        fitnesses = [r['fitness'] for r in results]
        avg_fitness = sum(fitnesses) / len(fitnesses)
        high_fitness = sum(1 for f in fitnesses if f >= fitness_threshold)
        logger.info("📊 [%s] Fitness stats: avg=%.3f, high_quality=%d/%d (%.1f%%)", scene_name, avg_fitness, high_fitness, len(fitnesses), 100.0*high_fitness/len(fitnesses))

    logger.info("💾 [%s] Saving manifest...", scene_name)
    manifest = {
        "scene": scene_name,
        "scene_dir": scene_dir,
        "output_root": os.path.join(TRAIN_SCENES_ROOT, scene_name),
        "out_dir": out_dir,
        "use_cupoch": USE_CUPOCH,
        "count": len(results),
        "total_time_seconds": total_elapsed,
        "objects": results,
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("  Saved manifest with %d objects", len(results))

    if mesh_info_list:
        logger.info("🔗 [%s] Merging %d meshes to scene-level GLB...", scene_name, len(mesh_info_list))
        merged_mesh_path = os.path.join(out_dir, "scene_merged_mesh.glb")
        merge_meshes(mesh_info_list, merged_mesh_path)
        logger.info("  ✅ Merged scene mesh saved: %s", merged_mesh_path)

    logger.info("=" * 80)
    logger.info("🎉 Scene [%s] alignment COMPLETED! Processed %d objects in %.1f minutes", scene_name, len(results), total_elapsed/60.0)
    logger.info("=" * 80)


if __name__ == "__main__":
    # 单对象调试（可改为你的路径）
    # obj_id = "6d42bfc2-a731-490b-bf8a-4253c9a8bbd6"
    # mesh_path = "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444526/6d42bfc2-a731-490b-bf8a-4253c9a8bbd6/output/sample.glb"
    # pcd_path = "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444526/6d42bfc2-a731-490b-bf8a-4253c9a8bbd6/pcds/6d42bfc2-a731-490b-bf8a-4253c9a8bbd6.ply"
    # out_dir = "/root/csz/code/Lasa1M/Debug"
    # stats, _ = align_one_object(obj_id, mesh_path, pcd_path, out_dir, max_attempts=50, candidate_label="debug")

    # 场景级（默认候选 patterns 已内置）
    target_scene_dir = "/root/csz/public-data/CA-1M/by_obj_id/extract_complete_results/47332609"
    logger.info("Executing alignment stage for %s", target_scene_dir)
    run_align_scene_for_scene(
        scene_dir=target_scene_dir,
        out_dir_name="aligned_multi_candidate",
        pcd_subdir="pcds",
        points=10000,
        icp_max_iter=50000,
        fitness_threshold=0.5,
        max_attempts=20,
        workers=12,
        use_staged_icp=True,
        use_colored_icp=False,
    )
