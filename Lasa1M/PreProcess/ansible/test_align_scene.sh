#!/bin/bash
# 测试 align_scene 阶段的脚本

set -e

# 激活 LASA1M 环境
eval "$(/root/csz/code/Base/bin/conda shell.bash hook)"
conda activate LASA1M

echo "=========================================="
echo "Testing align_scene stage"
echo "=========================================="
echo "Conda env: $CONDA_DEFAULT_ENV"
echo "Python: $(which python)"
echo ""

# 测试场景根目录（包含多个场景的目录）
SCENES_ROOT="/root/csz/public-data/CA-1M/by_obj_id/train_scenes"
# 测试单个场景名称（如果为空则处理所有场景）
TEST_SCENE_NAME="42444526"

if [ ! -d "$SCENES_ROOT" ]; then
    echo "Error: Scenes root not found: $SCENES_ROOT"
    echo "Please modify SCENES_ROOT variable in this script"
    exit 1
fi

if [ -n "$TEST_SCENE_NAME" ]; then
    TEST_SCENE_PATH="$SCENES_ROOT/$TEST_SCENE_NAME"
    if [ ! -d "$TEST_SCENE_PATH" ]; then
        echo "Error: Test scene not found: $TEST_SCENE_PATH"
        echo "Please modify TEST_SCENE_NAME variable in this script"
        exit 1
    fi
    echo "Test scene: $TEST_SCENE_NAME"
    echo "Full path: $TEST_SCENE_PATH"
else
    echo "Processing all scenes in: $SCENES_ROOT"
fi

echo ""
echo "Checking for required files..."
# 检查场景下的对象是否有必需的文件
if [ -n "$TEST_SCENE_NAME" ]; then
    echo "Checking objects in scene: $TEST_SCENE_NAME"
    found_objects=0
    for obj_dir in "$TEST_SCENE_PATH"/*; do
        if [ -d "$obj_dir" ]; then
            obj_name=$(basename "$obj_dir")
            mesh_file="$obj_dir/output/sample.glb"
            pcd_file="$obj_dir/pcds/${obj_name}.ply"
            
            if [ -f "$mesh_file" ] && [ -f "$pcd_file" ]; then
                echo "  ✓ Object $obj_name has required files"
                found_objects=$((found_objects + 1))
            elif [ -f "$mesh_file" ]; then
                echo "  ⚠ Object $obj_name missing PCD: $pcd_file"
            elif [ -f "$pcd_file" ]; then
                echo "  ⚠ Object $obj_name missing mesh: $mesh_file"
            fi
        fi
    done
    
    if [ $found_objects -eq 0 ]; then
        echo ""
        echo "WARNING: No valid objects found with both mesh and PCD files!"
        echo "The scene will be skipped during processing."
    fi
fi

echo ""
echo "Starting align_scene processing..."
echo ""

# 进入 ansible 目录
cd /root/csz/code/Lasa1M/PreProcess/ansible

# 确定要处理的目录（单个场景或所有场景）
if [ -n "$TEST_SCENE_NAME" ]; then
    PROCESS_DIR="$SCENES_ROOT/$TEST_SCENE_NAME"
else
    PROCESS_DIR="$SCENES_ROOT"
fi

# 运行 pipeline，只处理 align_scene 阶段
python pipeline.py \
    --stages align_scene \
    --align_scene_scenes_dir "$PROCESS_DIR" \
    --align_scene_out_dir_name "aligned" \
    --align_scene_output_subdir "output" \
    --align_scene_pcd_subdir "pcds" \
    --align_scene_points 20000 \
    --align_scene_icp_max_iter 50000 \
    --align_scene_icp_mode "point_to_point" \
    --align_scene_percentile 90.0 \
    --align_scene_unit_scale 1.0 \
    --host_index 0 \
    --total_hosts 1 \
    --skip_existing

echo ""
echo "=========================================="
echo "Test completed!"
if [ -n "$TEST_SCENE_NAME" ]; then
    echo "Check output at: $TEST_SCENE_PATH/aligned/"
    echo ""
    echo "Output files:"
    echo "  - manifest.json: 配准统计信息"
    echo "  - scene_merged_mesh.glb: 合并后的场景mesh (GLB格式)"
    echo "  - objs/<obj_id>/aligned_mesh.glb: 每个对象对齐后的mesh"
    echo "  - objs/<obj_id>/T_glb_to_world.npy: 每个对象的变换矩阵"
    echo "  - objs/<obj_id>/stats.json: 每个对象的配准统计"
else
    echo "Check output at: $SCENES_ROOT/*/aligned/"
fi
echo "=========================================="

