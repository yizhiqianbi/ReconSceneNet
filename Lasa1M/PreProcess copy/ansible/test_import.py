#!/usr/bin/env python3
"""测试导入是否正常"""

import sys
import os

print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("Python path:")
for p in sys.path:
    print(f"  - {p}")

print("\n测试导入 easydict:")
try:
    import easydict
    print(f"✓ easydict 导入成功: {easydict.__file__}")
except Exception as e:
    print(f"✗ easydict 导入失败: {e}")

print("\n测试导入 app_fine_no_frontend:")
try:
    # 添加 reconviagen 路径
    reconviagen_dir = os.path.join(os.path.dirname(__file__), "..", "..", "reconviagen-private")
    reconviagen_dir = os.path.abspath(reconviagen_dir)
    if reconviagen_dir not in sys.path:
        sys.path.insert(0, reconviagen_dir)
    print(f"Added reconviagen to sys.path: {reconviagen_dir}")
    
    # 添加 wheels 路径
    wheels_dir = os.path.join(reconviagen_dir, "wheels")
    if wheels_dir not in sys.path:
        sys.path.append(wheels_dir)
    print(f"Added wheels to sys.path: {wheels_dir}")
    
    # 添加 wheels 子模块路径
    for submodule in ['vggt', 'dust3r', 'mast3r']:
        submodule_path = os.path.join(wheels_dir, submodule)
        if os.path.exists(submodule_path) and submodule_path not in sys.path:
            sys.path.append(submodule_path)
            print(f"Added {submodule} to sys.path: {submodule_path}")
    
    # 设置环境变量
    os.environ['SPCONV_ALGO'] = 'native'
    print("Set SPCONV_ALGO=native")
    
    import app_fine_no_frontend
    print(f"✓ app_fine_no_frontend 导入成功")
except Exception as e:
    print(f"✗ app_fine_no_frontend 导入失败: {e}")
    import traceback
    traceback.print_exc()

