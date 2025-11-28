import os
import sys
import open3d as o3d
import numpy as np
import trimesh
import matplotlib
matplotlib.use('Agg')  # 无头模式
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


pcd1_path = "/root/csz/public-data/CA-1M/by_obj_id/3dod/42444503/42444503.ply"
pcd2_path = "/root/csz/public-data/CA-1M/by_obj_id/3dod_transform/42444503.ply"
glb_path = "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444503/aligned/scene_merged_mesh.glb"
output_dir = "/root/csz/code/Lasa1M/vis_output"


def render_views_matplotlib(point_clouds_with_colors, meshes, output_prefix, dpi=150):
    """使用 matplotlib 从多个角度渲染场景"""
    
    # 定义不同视角
    views = {
        "front": {"elev": 0, "azim": 0},
        "top": {"elev": 90, "azim": 0},
        "side": {"elev": 0, "azim": 90},
        "diagonal": {"elev": 30, "azim": 45},
    }
    
    for view_name, angles in views.items():
        fig = plt.figure(figsize=(16, 12))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制点云
        for points, colors, label in point_clouds_with_colors:
            # 降采样以加速渲染
            if len(points) > 50000:
                indices = np.random.choice(len(points), 50000, replace=False)
                points_sample = points[indices]
            else:
                points_sample = points
            
            ax.scatter(points_sample[:, 0], 
                      points_sample[:, 1], 
                      points_sample[:, 2],
                      c=colors, 
                      s=1, 
                      alpha=0.6,
                      label=label)
        
        # 绘制 mesh（简化为线框）
        for vertices, faces, color, label in meshes:
            # 只绘制边缘线（采样一部分面）
            sample_size = min(len(faces), 5000)
            face_indices = np.random.choice(len(faces), sample_size, replace=False)
            
            for face_idx in face_indices:
                face = faces[face_idx]
                triangle = vertices[face]
                # 画三角形的边
                triangle = np.vstack([triangle, triangle[0]])  # 闭合三角形
                ax.plot3D(triangle[:, 0], triangle[:, 1], triangle[:, 2], 
                         color=color, alpha=0.1, linewidth=0.3)
        
        # 设置视角
        ax.view_init(elev=angles["elev"], azim=angles["azim"])
        
        # 设置坐标轴范围（保持比例）
        all_points = np.vstack([points for points, _, _ in point_clouds_with_colors])
        max_range = np.array([all_points[:, 0].max() - all_points[:, 0].min(),
                             all_points[:, 1].max() - all_points[:, 1].min(),
                             all_points[:, 2].max() - all_points[:, 2].min()]).max() / 2.0
        
        mid_x = (all_points[:, 0].max() + all_points[:, 0].min()) * 0.5
        mid_y = (all_points[:, 1].max() + all_points[:, 1].min()) * 0.5
        mid_z = (all_points[:, 2].max() + all_points[:, 2].min()) * 0.5
        
        ax.set_xlim(mid_x - max_range, mid_x + max_range)
        ax.set_ylim(mid_y - max_range, mid_y + max_range)
        ax.set_zlim(mid_z - max_range, mid_z + max_range)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.legend()
        ax.set_title(f'视角: {view_name}', fontsize=14, fontproperties='SimHei')
        
        # 保存图片
        output_path = f"{output_prefix}_{view_name}.png"
        plt.savefig(output_path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print(f"✓ 保存图片: {output_path}")


def main():
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 加载第一个点云（原始 3DOD）
    print(f"\n加载点云 1: {pcd1_path}")
    pcd1 = o3d.io.read_point_cloud(pcd1_path)
    print(f"点云 1 点数: {len(pcd1.points)}")
    print(f"点云 1 范围: min={np.asarray(pcd1.points).min(axis=0)}, max={np.asarray(pcd1.points).max(axis=0)}")
    
    # 设置为红色
    pcd1.paint_uniform_color([1.0, 0.0, 0.0])
    
    # 加载第二个点云（变换后的 3DOD）
    print(f"\n加载点云 2: {pcd2_path}")
    pcd2 = o3d.io.read_point_cloud(pcd2_path)
    print(f"点云 2 点数: {len(pcd2.points)}")
    print(f"点云 2 范围: min={np.asarray(pcd2.points).min(axis=0)}, max={np.asarray(pcd2.points).max(axis=0)}")
    
    # 设置为绿色
    pcd2.paint_uniform_color([0.0, 1.0, 0.0])
    
    points1_np = np.asarray(pcd1.points)
    points2_np = np.asarray(pcd2.points)
    
    print("\n" + "="*60)
    print("渲染 1: 两个点云对比（红色=原始，绿色=变换后）")
    print("="*60)
    render_views_matplotlib(
        point_clouds_with_colors=[
            (points1_np, 'red', '原始3DOD'),
            (points2_np, 'green', '变换后3DOD')
        ],
        meshes=[],
        output_prefix=os.path.join(output_dir, "alignment_both"),
        dpi=150
    )
    
    print("\n" + "="*60)
    print("渲染 2: 仅原始点云（红色）")
    print("="*60)
    render_views_matplotlib(
        point_clouds_with_colors=[
            (points1_np, 'red', '原始3DOD')
        ],
        meshes=[],
        output_prefix=os.path.join(output_dir, "alignment_pcd1_only"),
        dpi=150
    )
    
    print("\n" + "="*60)
    print("渲染 3: 仅变换后点云（绿色）")
    print("="*60)
    render_views_matplotlib(
        point_clouds_with_colors=[
            (points2_np, 'green', '变换后3DOD')
        ],
        meshes=[],
        output_prefix=os.path.join(output_dir, "alignment_pcd2_only"),
        dpi=150
    )
    
    # 加载场景 mesh
    if os.path.exists(glb_path):
        print("\n" + "="*60)
        print("渲染 4: 点云 + 场景 mesh")
        print("="*60)
        print(f"加载场景: {glb_path}")
        
        scene_mesh_tri = trimesh.load(glb_path)
        
        # 准备 mesh 数据用于 matplotlib
        mesh_data = []
        if isinstance(scene_mesh_tri, trimesh.Scene):
            for name, mesh in scene_mesh_tri.geometry.items():
                if isinstance(mesh, trimesh.Trimesh):
                    mesh_data.append((mesh.vertices, mesh.faces, 'gray', f'场景-{name}'))
        else:
            mesh_data.append((scene_mesh_tri.vertices, scene_mesh_tri.faces, 'gray', '场景'))
        
        print(f"场景包含 {len(mesh_data)} 个 mesh")
        
        # 渲染：两个点云 + 场景
        render_views_matplotlib(
            point_clouds_with_colors=[
                (points1_np, 'red', '原始3DOD'),
                (points2_np, 'green', '变换后3DOD')
            ],
            meshes=mesh_data,
            output_prefix=os.path.join(output_dir, "alignment_with_scene"),
            dpi=150
        )
    
    print("\n" + "="*60)
    print(f"✅ 所有图片已保存到: {output_dir}")
    print("="*60)
    print("\n颜色说明：")
    print("  🔴 红色 = 原始 3DOD 点云")
    print("  🟢 绿色 = 变换后的 3DOD 点云")
    print("  ⚪ 灰色 = 场景 mesh")
    print("\n对齐质量：如果红色和绿色点云重合度高，说明对齐效果好")


if __name__ == "__main__":
    main()
