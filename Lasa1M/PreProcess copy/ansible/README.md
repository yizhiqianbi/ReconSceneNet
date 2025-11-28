# Lasa1M PreProcess Pipeline - Ansible 使用文档

本文档介绍如何使用 Ansible 在多主机上运行 Lasa1M 数据处理流水线。

## 目录结构

```
ansible/
├── site.yml                    # 主 playbook
├── inventory/
│   └── hosts.ini              # 主机清单
├── group_vars/
│   └── all.yml                # 全局变量配置
├── roles/
│   └── pipeline/
│       └── tasks/
│           └── main.yml       # 任务定义
├── pipeline.py                # 核心流水线脚本
├── stage_*.py                 # 各阶段实现
└── readme.md                  # 本文档
```

## 支持的阶段（stages）

| 阶段名称 | 说明 | GPU | 输入 | 输出 |
|---------|------|-----|------|------|
| `extract` | 从原始场景提取对象 | 否 | `scenes_dir/*` | `extract_to/scene/obj_id/` |
| `raw_jpg` | 生成 raw_jpg 图像 | 否 | 对象目录 | `raw_jpg/` |
| `pcd` | 生成点云 | 是 | `raw_jpg/` | `pcd/` |
| `sam` | SAM 分割 | 是 | `raw_jpg/` + `pcd/` | `sam_mask/` |
| `sam2` / `gsam` | SAM2 分割 | 是 | `raw_jpg/` + `pcd/` | `sam_mask/` |
| `ca1m_filter` | CA-1M 过滤 | 是 | `raw_jpg/` | `ca1m_filter_*.json` |
| `vlm` | VLM 评估 | 是 | `masked_image/` | `vlm_eval/` |
| `vlm_fixture` | VLM 硬装过滤 | 是 | `masked_image/` | `masked_image_nofix/` |
| `get_view` | 视图过滤 | 否 | `masked_image/` | 过滤后的 `masked_image/` |
| `reconviagen` | 3D 重建 | 是 | `selected_view/masked/` | `output/sample.glb` |

## ReconViaGen 阶段详解

### 功能说明

`reconviagen` 阶段使用 ReconViaGen 模型从多视图图像生成 3D 模型（GLB 格式）。

**核心特性**：
- 自动过滤图片数量：
  - **少于 3 张**：跳过该对象
  - **3-6 张**：直接使用
  - **多于 6 张**：智能降采样到 6 张
- 边界检测：优先删除前景接触图片边界的图像
- 预处理：自动调用 `preprocess_images()` 与 `app_fine_no_frontend.py` 保持一致

### 输入要求

每个对象目录需包含：
```
obj_id/
└── selected_view/
    └── masked/
        ├── img_001.png
        ├── img_002.png
        └── ...
```

图像要求：
- 格式：PNG/JPG/JPEG/WebP
- 背景：黑色（RGB < 10）
- 前景：分割后的对象（非黑色像素）

### 输出结果

```
obj_id/
└── output/
    ├── sample.mp4      # 预览视频
    ├── sample.glb      # 3D 模型（含纹理）
    └── sample.ply      # Gaussian PLY（如果启用 --save_gaussian）
```

## 使用示例

### 1. 单机运行 ReconViaGen（推荐）

运行前确保：
- 已完成 `extract` + `get_view` 阶段
- `selected_view/masked/` 目录中有过滤后的图片

```bash
# 在本机运行 reconviagen
ansible-playbook -i inventory/hosts.ini site.yml \
  -e "stages=reconviagen" \
  -e "extract_to=~/public-data/CA-1M/by_obj_id/train_scenes" \
  -e "reconviagen_seed=0" \
  -e "reconviagen_ss_guidance_strength=7.5" \
  -e "reconviagen_ss_sampling_steps=30" \
  -e "reconviagen_slat_guidance_strength=3.0" \
  -e "reconviagen_slat_sampling_steps=12" \
  -e "reconviagen_refine=Yes" \
  -e "reconviagen_registration_num_frames=30" \
  -e "reconviagen_mesh_simplify=0.95" \
  -e "reconviagen_texture_size=1024" \
  -e "gpus=0,1,2,3" \
  --limit 4090-01
```

### 2. 多机并行运行

```bash
# 在 4090-01 到 4090-04 四台机器上并行运行
ansible-playbook -i inventory/hosts.ini site.yml \
  -e "stages=reconviagen" \
  -e "extract_to=~/public-data/CA-1M/by_obj_id/train_scenes" \
  -e "gpus=0,1,2,3" \
  --limit 4090-01,4090-02,4090-03,4090-04
```

多机模式下，场景会自动按主机数量轮询分配：
- 主机 0 处理：场景 0, 4, 8, 12, ...
- 主机 1 处理：场景 1, 5, 9, 13, ...
- 主机 2 处理：场景 2, 6, 10, 14, ...
- 主机 3 处理：场景 3, 7, 11, 15, ...

### 3. 完整流水线示例（extract → get_view → reconviagen）

```bash
# 第一步：提取对象
ansible-playbook -i inventory/hosts.ini site.yml \
  -e "stages=extract" \
  -e "extract_from=~/public-data/CA-1M/train_scenes" \
  -e "extract_to=~/public-data/CA-1M/by_obj_id/train_scenes" \
  --limit 4090-01

# 第二步：视图过滤（假设已运行 sam2 和 vlm）
ansible-playbook -i inventory/hosts.ini site.yml \
  -e "stages=get_view" \
  -e "extract_to=~/public-data/CA-1M/by_obj_id/train_scenes" \
  -e "gv_mask_source=sam_mask_sam2" \
  -e "gv_min_coverage=4.0" \
  -e "gv_max_coverage=70.0" \
  -e "gv_max_edge_pixels=20" \
  -e "gv_max_images_after=10" \
  --limit 4090-01

# 第三步：ReconViaGen 生成 3D 模型
ansible-playbook -i inventory/hosts.ini site.yml \
  -e "stages=reconviagen" \
  -e "extract_to=~/public-data/CA-1M/by_obj_id/train_scenes" \
  -e "gpus=0,1,2,3" \
  --limit 4090-01
```

### 4. 组合多个阶段

```bash
# 连续运行多个阶段
ansible-playbook -i inventory/hosts.ini site.yml \
  -e "stages=extract,pcd,sam2,get_view,reconviagen" \
  -e "extract_from=~/public-data/CA-1M/train_scenes" \
  -e "extract_to=~/public-data/CA-1M/by_obj_id/train_scenes" \
  -e "gpus=0,1,2,3" \
  --limit 4090-01
```

## ReconViaGen 参数说明

| 参数名称 | 默认值 | 说明 |
|---------|--------|------|
| `reconviagen_seed` | `0` | 随机种子 |
| `reconviagen_ss_guidance_strength` | `7.5` | Stage 1 引导强度 |
| `reconviagen_ss_sampling_steps` | `30` | Stage 1 采样步数 |
| `reconviagen_slat_guidance_strength` | `3.0` | Stage 2 引导强度 |
| `reconviagen_slat_sampling_steps` | `12` | Stage 2 采样步数 |
| `reconviagen_multiimage_algo` | `multidiffusion` | 多图算法（stochastic/multidiffusion） |
| `reconviagen_refine` | `Yes` | 是否精化（Yes/No） |
| `reconviagen_registration_num_frames` | `30` | 配准帧数 |
| `reconviagen_trellis_stage1_lr` | `0.1` | Trellis stage 1 学习率 |
| `reconviagen_trellis_stage1_start_t` | `0.6` | Trellis stage 1 起始时间 |
| `reconviagen_trellis_stage2_lr` | `0.1` | Trellis stage 2 学习率 |
| `reconviagen_trellis_stage2_start_t` | `0.6` | Trellis stage 2 起始时间 |
| `reconviagen_mesh_simplify` | `0.95` | 网格简化比例 |
| `reconviagen_texture_size` | `1024` | 纹理尺寸 |
| `reconviagen_save_gaussian` | `false` | 是否保存 Gaussian PLY |

## 常见配置参数

### GPU 配置

```bash
# 使用特定 GPU
-e "gpus=0,1"

# 使用所有 GPU（自动检测）
-e "gpus=0,1,2,3"

# PCD 阶段每 GPU 并发进程数（提高吞吐）
-e "pcd_procs_per_gpu=2"

# CA-1M Filter 每 GPU 并发进程数
-e "ca1m_filter_procs_per_gpu=4"
```

### 路径配置

```bash
# 数据源目录
-e "extract_from=~/public-data/CA-1M/train_scenes"

# 输出目录（按对象组织）
-e "extract_to=~/public-data/CA-1M/by_obj_id/train_scenes"

# Conda 环境
-e "env_name=LASA1M"
-e "conda_root=/root/csz/code/Base"
```

### 主机限制

```bash
# 只在特定主机运行
--limit 4090-01

# 在多台主机运行
--limit 4090-01,4090-02

# 在所有主机运行（默认）
# 不加 --limit 参数
```

## 目录结构示例

### 输入目录结构（extract_to）

```
~/public-data/CA-1M/by_obj_id/train_scenes/
├── scene_001/
│   ├── obj_uuid_001/
│   │   ├── raw_jpg/              # 原始图片
│   │   │   ├── frame_001.jpg
│   │   │   └── ...
│   │   ├── pcd/                  # 点云
│   │   │   └── point_cloud.ply
│   │   ├── sam_mask_sam2/        # SAM2 mask
│   │   │   ├── frame_001.png
│   │   │   └── ...
│   │   ├── masked_image/         # 遮罩图片
│   │   │   └── sam_mask_sam2/
│   │   │       ├── frame_001.png
│   │   │       └── ...
│   │   ├── selected_view/        # 过滤后的视图
│   │   │   └── masked/
│   │   │       ├── img_001.png   # <- ReconViaGen 输入
│   │   │       ├── img_002.png
│   │   │       └── ...
│   │   └── output/               # ReconViaGen 输出
│   │       ├── sample.mp4
│   │       └── sample.glb        # <- 最终 3D 模型
│   └── obj_uuid_002/
│       └── ...
└── scene_002/
    └── ...
```

## 调试与日志

### 查看日志

Ansible 会自动输出详细日志，包括：
- 每个阶段的进度
- GPU 分配情况
- 失败的场景/对象

```bash
# 增加日志详细度
ansible-playbook -vvv ...
```

### 跳过已完成对象

ReconViaGen 默认跳过已有 `output/sample.glb` 的对象：

```bash
# 在 group_vars/all.yml 中配置
skip_existing: true

# 或命令行覆盖
-e "skip_existing=false"
```

### 测试单个对象

可以直接调用 Python 脚本测试：

```bash
cd /root/csz/code/Lasa1M/PreProcess/ansible

# 激活环境
conda activate LASA1M

# 测试单个场景的 reconviagen
python -c "
from stage_reconviagen import run_reconviagen_for_scene
run_reconviagen_for_scene(
    scene_dir='~/public-data/CA-1M/by_obj_id/train_scenes/scene_001',
    device='cuda',
    skip_existing=True,
    seed=0,
    ss_guidance_strength=7.5,
    ss_sampling_steps=30,
    slat_guidance_strength=3.0,
    slat_sampling_steps=12,
    multiimage_algo='multidiffusion',
    refine='Yes',
    registration_num_frames=30,
    mesh_simplify=0.95,
    texture_size=1024,
    save_gaussian=False
)
"
```

## 故障排除

### 1. 图片过滤导致对象被跳过

**现象**：日志显示 `Skip: <3 images after filtering`

**原因**：
- 原始图片少于 3 张
- 或所有图片前景都严重接触边界

**解决**：
- 检查 `selected_view/masked/` 目录的图片质量
- 调整 `get_view` 阶段的参数以保留更多图片

### 2. ReconViaGen 显存不足（常见）

**现象**：`CUDA out of memory` 或 `[Refine] Error: CUDA out of memory`

**原因**：ReconViaGen 包含多个大模型（Trellis + VGGT + BiRefNet + DreamSim + MASt3R），显存占用约 20-22 GB

**解决方案**：

#### 方案 A：禁用 Refine（推荐，节省显存）
```bash
ansible-playbook -i inventory/hosts.ini site.yml \
  -e "stages=reconviagen" \
  -e "reconviagen_refine=No" \
  -e "gpus=0"
```

#### 方案 B：降低质量参数
```bash
# 降低纹理分辨率和网格复杂度
-e "reconviagen_texture_size=512" \
-e "reconviagen_mesh_simplify=0.90"
```

#### 方案 C：使用更大显存的 GPU
- 推荐：40GB+ 显存（A100/A6000）
- 最低：24GB 显存（3090/4090）

#### 方案 D：一次只用一个 GPU
```bash
# 避免多 GPU 并行争抢显存
-e "gpus=0"  # 只用 GPU 0
```

**已内置优化**：
- ✅ 每个对象处理后自动清理显存
- ✅ 设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- ✅ 模型只在 worker 启动时加载一次

### 3. 其他 GPU 内存不足（PCD/SAM 阶段）

**现象**：CUDA out of memory（非 ReconViaGen）

**解决**：
```bash
# 减少每 GPU 并发进程数
-e "pcd_procs_per_gpu=1"
-e "ca1m_filter_procs_per_gpu=2"

# 或只使用部分 GPU
-e "gpus=0,1"
```

### 4. 模型初始化失败

**现象**：`failed to import run_reconviagen_for_scene`

**解决**：
- 确保 `reconviagen-private` 目录存在
- 检查模型权重路径
- 确认 conda 环境已激活

## 性能优化建议

1. **GPU 并行**：
   - 单机 4 块 GPU：每块 GPU 处理一部分场景
   - 多机并行：轮询分配场景避免重复

2. **内存管理**：
   - ReconViaGen 显存占用较大（~10GB）
   - 建议每 GPU 只跑一个 ReconViaGen 进程
   - PCD/SAM 阶段可以增加并发度

3. **存储优化**：
   - 使用 NFS 共享存储（多机访问相同数据）
   - 或使用 rsync 预先同步数据到本地

## 相关文件

- `stage_reconviagen.py`: ReconViaGen 阶段实现
- `pipeline.py`: 流水线调度器
- `group_vars/all.yml`: 默认参数配置
- `inventory/hosts.ini`: 主机清单

## 更新日志

- **2025-10-11**: 添加 ReconViaGen 图片过滤逻辑（<3 跳过，>6 降采样）
- 初版：基础流水线支持

---

如有问题，请联系数据团队或查看代码注释。

