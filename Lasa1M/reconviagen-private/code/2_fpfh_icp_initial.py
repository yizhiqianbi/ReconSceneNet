import argparse
import numpy as np
import open3d as o3d
import copy
import os


def centroid_and_radius_percentile(pcd, percentile=98):
    pts = np.asarray(pcd.points)
    c = pts.mean(axis=0)
    dists = np.linalg.norm(pts - c, axis=1)
    r = np.percentile(dists, percentile)
    return c, float(r)


def scale_about_center(geom, scale: float, center: np.ndarray):
    T = np.eye(4); T[:3, 3] = -center
    S = np.eye(4); S[0,0] = S[1,1] = S[2,2] = scale
    TinV = np.eye(4); TinV[:3, 3] = center

    geom.transform(T)
    geom.transform(S)
    geom.transform(TinV)
    return geom

def preprocess_point_cloud(pcd, voxel_size):

    pcd_down = pcd.voxel_down_sample(voxel_size)
    radius_normal = voxel_size * 2
    pcd_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=radius_normal, max_nn=30))
    radius_feature = voxel_size * 5
    print(f":: Compute FPFH feature with search radius {radius_feature:.3f}.")
    pcd_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=radius_feature, max_nn=100))
    return pcd_down, pcd_fpfh

def execute_fast_global_registration(source_down, target_down, source_fpfh, target_fpfh, voxel_size):
    distance_threshold = voxel_size * 0.5
    print(f":: Apply fast global registration with distance threshold {distance_threshold:.3f}")
    result = o3d.pipelines.registration.registration_fgr_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh,
        o3d.pipelines.registration.FastGlobalRegistrationOption(maximum_correspondence_distance=distance_threshold))
    return result


def main(args):
    
    path = args.path
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)
    
    vggt_path = os.path.join(path, "vggt.ply")
    obj_path = os.path.join(path, "reconviagen.obj")
    transform_path = os.path.join(path, "target_transform.npy")
    
    source_mesh = o3d.io.read_triangle_mesh(obj_path)
    source = source_mesh.sample_points_poisson_disk(args.num_points, init_factor=5)

    T = np.load(transform_path)
    source_aligned = copy.deepcopy(source)
    source_aligned.transform(np.linalg.inv(T))
    o3d.io.write_point_cloud(os.path.join(save_dir, "initial_source_aligned.ply"), source_aligned)

    source_mesh_aligned = copy.deepcopy(source_mesh)
    source_mesh_aligned.transform(np.linalg.inv(T))

    target = o3d.io.read_point_cloud(vggt_path)
    num_points_total = len(target.points)
    num_sample = min(args.num_points, num_points_total)  

    idx = np.random.choice(num_points_total, num_sample, replace=False)
    target_sampled = o3d.geometry.PointCloud()
    target_sampled.points = o3d.utility.Vector3dVector(np.asarray(target.points)[idx])

    source_s = source_aligned
    target_s = target_sampled

    cA, rA_98 = centroid_and_radius_percentile(source_s, 90)
    cB, rB_98 = centroid_and_radius_percentile(target_s, 90)

    s = rB_98 / rA_98
    print(f":: Scaling factor for source: {s:.6f}  (before clamp={rB_98 / rA_98:.6f})")
    source_scaled = copy.deepcopy(source_s)  
    scale_about_center(source_scaled, s, cA)

    source_mesh_scaled = copy.deepcopy(source_mesh_aligned)
    scale_about_center(source_mesh_scaled, s, cA)

    voxel_size = rB_98 / 50.0
    
    src_down, src_fpfh = preprocess_point_cloud(source_scaled, voxel_size)
    tgt_down, tgt_fpfh = preprocess_point_cloud(target_s, voxel_size)

    result_fast = execute_fast_global_registration(src_down, tgt_down, src_fpfh, tgt_fpfh, voxel_size)

    source_rough_aligned = copy.deepcopy(source_scaled).transform(result_fast.transformation)
    o3d.io.write_point_cloud(os.path.join(save_dir, "aligned_rough_source.ply"), source_rough_aligned)

    
    threshold = voxel_size*5   #original 3
    trans_init = result_fast.transformation    
    print(f"voxel_size={voxel_size:.5f}, icp_thresh={threshold:.5f}")

    reg_p2p = o3d.pipelines.registration.registration_icp(
        source_scaled, target_s, threshold, trans_init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(with_scaling=False),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=args.icp_max_iter))
    print("ICP fitness:", reg_p2p.fitness, " RMSE:", reg_p2p.inlier_rmse)

    T_t2s = reg_p2p.transformation
    source_aligned = copy.deepcopy(source_scaled).transform(T_t2s)

    os.makedirs(save_dir, exist_ok=True)
    ply_path = os.path.join(save_dir, "aligned_source.ply")
    npy_path = os.path.join(save_dir, "T_source_to_target.npy")

    o3d.io.write_point_cloud(ply_path, source_aligned)
    np.save(npy_path, T_t2s)

    source_mesh_aligned = copy.deepcopy(source_mesh_scaled)
    source_mesh_aligned.transform(T_t2s)

    mesh_path = os.path.join(save_dir, "aligned_source_mesh.obj")
    o3d.io.write_triangle_mesh(mesh_path, source_mesh_aligned)

    print(f"Saved aligned source to {ply_path}")
    print(f"Saved transformation matrix to {npy_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=str, required=True, help="Input path (e.g. your data or model path)")
    parser.add_argument("--save_dir", type=str, required=True, help="Directory to save results")
    parser.add_argument("--num_points", type=int, default=10000, help="FPS sample size per cloud")
    parser.add_argument("--icp_max_iter", type=int, default=10000, help="ICP max iterations")
    args = parser.parse_args()
    main(args)
