#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速测试单个场景的 align_scene 功能
"""

import sys
import os

# 添加当前目录到 path，以便导入 stage_align_scene
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stage_align_scene import run_align_scene_for_scene

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="测试单个场景的 align_scene")
    parser.add_argument("--scene_dir", required=True, help="场景目录路径")
    parser.add_argument("--out_dir_name", default="aligned", help="输出目录名")
    parser.add_argument("--output_subdir", default="output", help="mesh 子目录")
    parser.add_argument("--pcd_subdir", default="pcds", help="点云子目录")
    parser.add_argument("--workers", type=int, default=5, help="并行 worker 数量")
    parser.add_argument("--fitness_threshold", type=float, default=0.5, help="fitness 阈值")
    parser.add_argument("--max_attempts", type=int, default=10, help="最大重试次数")
    parser.add_argument("--points", type=int, default=20000, help="采样点数")
    parser.add_argument("--icp_max_iter", type=int, default=50000, help="ICP 最大迭代")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("🧪 Testing align_scene for single scene")
    print("=" * 80)
    print(f"Scene: {args.scene_dir}")
    print(f"Workers: {args.workers}")
    print(f"Fitness threshold: {args.fitness_threshold}")
    print(f"Max attempts: {args.max_attempts}")
    print("=" * 80)
    print()
    
    try:
        run_align_scene_for_scene(
            scene_dir=args.scene_dir,
            out_dir_name=args.out_dir_name,
            output_subdir=args.output_subdir,
            pcd_subdir=args.pcd_subdir,
            points=args.points,
            icp_max_iter=args.icp_max_iter,
            icp_mode="point_to_point",
            percentile=90.0,
            y_up_to_z_up=False,
            unit_scale=1.0,
            skip_existing=False,  # 强制重新处理
            fitness_threshold=args.fitness_threshold,
            max_attempts=args.max_attempts,
            workers=args.workers,
        )
        print()
        print("=" * 80)
        print("✅ Test completed successfully!")
        print("=" * 80)
    except Exception as e:
        print()
        print("=" * 80)
        print(f"❌ Test failed: {e}")
        print("=" * 80)
        import traceback
        traceback.print_exc()
        sys.exit(1)

