#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
直接测试单个场景的 align_scene 功能
"""

import os
import sys

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stage_align_scene import run_align_scene_for_scene

def test_single_scene():
    """测试单个场景的配准"""
    
    # 配置参数
    scene_dir = "/root/csz/public-data/CA-1M/by_obj_id/train_scenes/42444526"
    
    # 检查场景是否存在
    if not os.path.exists(scene_dir):
        print(f"错误：场景目录不存在: {scene_dir}")
        print("请修改 scene_dir 变量指向一个有效的场景目录")
        return False
    
    print("=" * 80)
    print("测试 Align Scene 阶段")
    print("=" * 80)
    print(f"场景目录: {scene_dir}")
    print(f"场景名称: {os.path.basename(scene_dir)}")
    print()
    
    # 检查场景下有哪些对象
    objects = []
    for item in sorted(os.listdir(scene_dir)):
        item_path = os.path.join(scene_dir, item)
        if not os.path.isdir(item_path):
            continue
        
        mesh_path = os.path.join(item_path, "output", "sample.glb")
        pcd_path = os.path.join(item_path, "pcds", f"{item}.ply")
        
        # 也检查pcds目录下的其他.ply文件
        pcd_dir = os.path.join(item_path, "pcds")
        if not os.path.exists(pcd_path) and os.path.isdir(pcd_dir):
            ply_files = [f for f in os.listdir(pcd_dir) if f.endswith('.ply')]
            if ply_files:
                pcd_path = os.path.join(pcd_dir, ply_files[0])
        
        has_mesh = os.path.exists(mesh_path)
        has_pcd = os.path.exists(pcd_path)
        
        if has_mesh or has_pcd:
            objects.append({
                'name': item,
                'has_mesh': has_mesh,
                'has_pcd': has_pcd,
                'mesh_path': mesh_path if has_mesh else None,
                'pcd_path': pcd_path if has_pcd else None,
            })
    
    print(f"发现 {len(objects)} 个对象：")
    valid_objects = 0
    for obj in objects:
        status = "✓" if (obj['has_mesh'] and obj['has_pcd']) else "⚠"
        print(f"  {status} {obj['name']}: mesh={obj['has_mesh']}, pcd={obj['has_pcd']}")
        if obj['has_mesh'] and obj['has_pcd']:
            valid_objects += 1
    
    print()
    print(f"可配准对象数量: {valid_objects}")
    
    if valid_objects == 0:
        print()
        print("错误：没有找到可配准的对象（需要同时有mesh和pcd）")
        return False
    
    print()
    print("开始配准...")
    print("-" * 80)
    
    try:
        # 调用配准函数
        run_align_scene_for_scene(
            scene_dir=scene_dir,
            out_dir_name="aligned",
            output_subdir="output",  # 使用 output 而不是 output2
            pcd_subdir="pcds",
            points=20000,
            icp_max_iter=50000,
            icp_mode="point_to_point",
            percentile=90.0,
            y_up_to_z_up=False,
            unit_scale=1.0,
            skip_existing=False,  # 不跳过已存在的，强制重新计算
        )
        
        print("-" * 80)
        print()
        print("=" * 80)
        print("配准完成！")
        print("=" * 80)
        
        # 检查输出
        output_dir = os.path.join(scene_dir, "aligned")
        print(f"\n输出目录: {output_dir}")
        print("\n生成的文件：")
        
        manifest_path = os.path.join(output_dir, "manifest.json")
        if os.path.exists(manifest_path):
            print(f"  ✓ manifest.json (配准统计信息)")
            import json
            with open(manifest_path, 'r') as f:
                manifest = json.load(f)
            print(f"    - 成功配准对象数: {manifest.get('count', 0)}")
        
        merged_mesh = os.path.join(output_dir, "scene_merged_mesh.glb")
        if os.path.exists(merged_mesh):
            size_mb = os.path.getsize(merged_mesh) / 1024 / 1024
            print(f"  ✓ scene_merged_mesh.glb ({size_mb:.2f} MB)")
        
        objs_dir = os.path.join(output_dir, "objs")
        if os.path.isdir(objs_dir):
            obj_count = len([d for d in os.listdir(objs_dir) if os.path.isdir(os.path.join(objs_dir, d))])
            print(f"  ✓ objs/ 目录 ({obj_count} 个对象)")
            
            # 显示每个对象的输出文件
            for obj_name in sorted(os.listdir(objs_dir)):
                obj_path = os.path.join(objs_dir, obj_name)
                if os.path.isdir(obj_path):
                    aligned_glb = os.path.join(obj_path, "aligned_mesh.glb")
                    if os.path.exists(aligned_glb):
                        size_mb = os.path.getsize(aligned_glb) / 1024 / 1024
                        print(f"    - {obj_name}/aligned_mesh.glb ({size_mb:.2f} MB)")
        
        print()
        return True
        
    except Exception as e:
        print()
        print("=" * 80)
        print(f"配准失败: {e}")
        print("=" * 80)
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_single_scene()
    sys.exit(0 if success else 1)

