# Align Scene Stage 使用说明

## 功能概述

`align_scene` 阶段用于将生成的对象 mesh 与场景点云进行配准对齐。该阶段直接调用 `run_align_20251104_0347.py` 的完整配准流程，基于 VGGT + MASt3R 进行多视图配准，将 TRELLIS 生成的对象 mesh 对齐到场景的世界坐标系中。

## 工作原理

本 stage 封装了 `run_align_20251104_0347.py` 中的 `process_once` 函数，提供多 GPU 并行处理能力。

### 输入要求

每个对象目录需要包含：
- `masked_image/sam_mask_sam2/*.png` - 掩码图像
- `gt/{timestamp}/depth.png` - 深度图
- `output/sample.glb` - TRELLIS 生成的 mesh
- `output/sample.ply` - Gaussian Splatting
- `pcds/{obj_id}.ply` - 场景点云 GT
- `info.json` - 相机参数信息

### 输出结果

在 `aligned/{obj_id}/` 目录下生成：
- `aligned.glb` - 对齐后的 mesh
- `target_transforms_best.npz` - 变换矩阵等信息
- `gt_pcd.ply` - GT 点云副本

## 配置说明

### 在 group_vars/all.yml 中配置：

```yaml
# Align Scene 阶段默认配置（基于 VGGT + MASt3R）
align_scene_scenes_dir: "/root/csz/public-data/CA-1M/by_obj_id/train_scenes"
align_scene_out_dir_name: "aligned"         # 输出目录名
# align_scene_gpus: "0,1,2,3"               # 可选：指定GPU（留空则使用所有可见GPU）
```

> **说明**: 配准参数由 `run_align_20251104_0347.process_once` 内部控制，无需额外配置。

### 设置 stages 变量：

```yaml
stages: "align_scene"
```

或组合使用（先生成mesh再配准）：

```yaml
stages: "trellis,align_scene"
```

## 运行示例

### 单机运行：

```bash
ansible-playbook -i inventory/hosts.ini site.yml --limit localhost
```

### 多机并行运行：

```bash
ansible-playbook -i inventory/hosts.ini site.yml
```

### 指定场景：

通过在 `/root/csz/public-data/CA-1M/by_obj_id/selected_scene_ids.json` 中指定场景列表：

```json
{
  "scene_ids": ["47332609", "42444503", ...]
}
```

如果文件不存在，会自动从 `align_scene_scenes_dir` 目录读取所有场景。

## 依赖说明

### Python 包：
- `torch` - PyTorch
- `open3d` - 点云处理
- `trimesh` - Mesh 处理
- `numpy`, `PIL` - 基础库
- `cv2` - OpenCV

### 模型：
- **VGGT**: `Stable-X/trellis-vggt-v0-2`
- **MASt3R**: `naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric`

模型会在首次运行时自动下载到 `~/.cache/huggingface/hub/`。

### 代码依赖：

需要 `reconviagen-private` 目录（相对于 ansible 目录的 `../../reconviagen-private`）：

```
reconviagen-private/
├── run_align_20251104_0347.py  # 配准核心实现
└── wheels/
    ├── vggt/
    ├── dust3r/
    └── mast3r/
```

## 目录结构

### 输入结构（每个对象目录）：
```
{scene_id}/
└── {obj_id}/
    ├── masked_image/
    │   └── sam_mask_sam2/
    │       ├── {timestamp_1}.png
    │       ├── {timestamp_2}.png
    │       └── ...
    ├── gt/
    │   ├── {timestamp_1}/
    │   │   └── depth.png
    │   ├── {timestamp_2}/
    │   │   └── depth.png
    │   └── ...
    ├── output/
    │   ├── sample.glb          # TRELLIS 生成的 mesh
    │   └── sample.ply          # Gaussian Splatting
    ├── pcds/
    │   └── {obj_id}.ply        # 场景点云 GT
    └── info.json               # 相机参数
```

### 输出结构：
```
{scene_id}/
└── aligned/
    └── {obj_id}/
        ├── aligned.glb                    # 对齐后的 mesh
        ├── target_transforms_best.npz     # 变换矩阵
        └── gt_pcd.ply                     # GT点云副本
```

## 性能优化

1. **GPU 并行**：每个 GPU 处理不同的场景，充分利用多卡资源
2. **图像过滤**：`process_once` 内部自动过滤质量差的图像（`filter_poor_images=True`）
3. **模型复用**：每个 worker 只加载一次 VGGT 和 MASt3R 模型
4. **主机分片**：多主机环境下自动分片，避免重复处理
5. **跳过已完成**：`skip_existing` 避免重复处理已对齐的对象

## 常见问题

### 1. 模型加载失败

**问题**: `Failed to initialize alignment models`

**解决**: 
- 检查网络连接，确保能访问 Hugging Face
- 或手动下载模型到 `~/.cache/huggingface/hub/`
- 检查 CUDA 是否可用

### 2. 对象跳过处理

**问题**: 日志显示 "Object not ready"

**原因**: 缺少必需的输入文件

**检查清单**:
- [ ] `masked_image/sam_mask_sam2/` 目录存在且有 `.png` 图像
- [ ] 对应的 `gt/{timestamp}/depth.png` 深度图存在
- [ ] `output/sample.glb` 存在
- [ ] `output/sample.ply` 存在
- [ ] `pcds/{obj_id}.ply` 存在
- [ ] `info.json` 存在

### 3. GPU 内存不足

**问题**: CUDA out of memory

**解决**:
- 减少同时运行的 GPU worker 数量（调整 `align_scene_gpus`）
- 使用更少的 GPU 并行
- 检查是否有其他进程占用 GPU 内存

### 4. 导入错误

**问题**: `Failed to import process_once`

**解决**:
- 检查 `reconviagen-private` 目录是否存在且位置正确
- 检查目录结构：`../../reconviagen-private/run_align_20251104_0347.py`
- 检查 Python 路径配置

### 5. 配准失败但没有报错

**问题**: 进程完成但没有生成 `aligned.glb`

**原因**: 配准质量检查失败（IOU 过低、匹配点不足等）

**调试**:
- 检查输入图像质量
- 查看对象 mesh 是否合理
- 检查深度图是否正确

## 实现细节

### 核心函数调用链：

```python
# pipeline.py
align_scene_gpu_worker()
    ├── init_align_models_once()  # 初始化 VGGT + MASt3R 模型（一次）
    └── run_align_scene_for_scene()  # stage_align_scene_jinjian.py
        └── for each object:
            └── process_once()  # 来自 run_align_20251104_0347.py
                ├── filter_by_mask_area_and_boundary()  # 过滤质量差的图像
                ├── gs_load_ply()  # 加载 Gaussian Splatting
                ├── align_images_to_generated_mesh()  # 核心配准逻辑
                │   ├── VGGT 估计相机外参
                │   ├── MASt3R 特征匹配和位姿精化
                │   └── 点云配准计算变换矩阵
                └── put_back_mesh()  # 应用变换到 mesh
```

### 全局变量：

在 `run_align_20251104_0347.py` 中使用了两个全局变量：
- `pipeline`: TrellisVGGTTo3DPipeline 实例
- `mast3r_model`: AsymmetricMASt3R 实例

这两个变量在 `init_align_models_once()` 中初始化，确保每个 worker 只加载一次。

## 日志说明

### 正常运行日志：
```
[AlignScene] Scenes root: /root/csz/public-data/CA-1M/by_obj_id/train_scenes
[AlignScene] Loaded 100 scenes from JSON
[AlignScene] Host 0/10 processing 10 scenes
[AlignScene] Using GPUs: [0, 1, 2, 3]
[AlignScene] Spawning 4 GPU workers
[AlignScene] GPU 0: 3 scenes
...
Initializing alignment models for GPU worker 0
Loading VGGT and MASt3R models...
Alignment models initialized successfully on GPU 0
Processing scene: /root/.../47332609
Found 15 objects in scene 47332609
Ready objects: 12 / 15
Aligning object: 1e95446b-6dd6-4491-9c62-73fbd509f8fe
Successfully aligned: 1e95446b-6dd6-4491-9c62-73fbd509f8fe
...
Scene 47332609 completed: success=10, skip=2, fail=0, total=12
```

### 错误日志示例：
```
Object not ready: bad-obj-id  # 缺少必需文件
Failed to align object xxx: ...  # 配准失败
```

## 注意事项

1. **磁盘空间**: 每个对齐结果约占用 10-50MB
2. **运行时间**: 每个对象约需 30-120 秒（取决于图像数量和 GPU 性能）
3. **内存需求**: 每个 GPU worker 约需 8-12GB 显存
4. **稳定性**: 部分对象可能因质量问题配准失败，属于正常现象
5. **依赖路径**: 确保 `reconviagen-private` 在正确位置

## 相关文件

- `stage_align_scene_jinjian.py` - Stage 封装（本模块）
- `pipeline.py` - 流水线集成和 GPU worker
- `roles/pipeline/tasks/main.yml` - Ansible playbook
- `group_vars/all.yml` - 配置变量
- `../../reconviagen-private/run_align_20251104_0347.py` - 配准核心实现
