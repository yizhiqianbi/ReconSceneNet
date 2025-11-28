# ReconViaGen 对齐与重建脚本（code/）

本目录包含围绕 ReconViaGen/Trellis-VGGT 的若干实用脚本，用于：

- 估计相机、生成中间点云，并将“渲染/重建结果”与“真实图像几何”对齐（1_image_reg.py）
- 基于 FPFH+FGR 的粗配准与 ICP 精配准，完成网格/点云的空间对齐（2_fpfh_icp_initial.py 与 4_fpfh_icp_final.py）
- 直接用 VGGT 生成“物理量纲更稳定”的点云（vggt_real_scale.ply）（3_vggt.py）

典型流程：图像→估计相机与点云→重建网格→粗对齐→精对齐。

---

## 环境依赖

- Python 3.10，CUDA 可用的 PyTorch
- open3d（用于 FPFH/ICP）
- trellis 与相关 wheels（本仓库已集成）
- 运行前建议设置：`SPCONV_ALGO=native`

示例（已在上层模块中做过）：

```bash
export SPCONV_ALGO=native
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

---

## 数据准备

部分脚本假设两路数据目录（dir1、dir2）具有如下结构：

```
<dir>/
 ├─ images/   # RGB 图
 └─ masks/    # 与 images 同名的单通道遮罩（白=前景，黑=背景）
```

遮罩用于将前景叠到 RGBA 中，以去背景影响。

---

## 脚本说明与用法

### 1) 1_image_reg.py — 图像级几何对齐与中间产物

- 作用：加载两路图像，利用 Trellis-VGGT/MASt3R 估计相机与点云；根据渲染与真实图像的几何对应，计算对齐变换；导出中间点云与网格。
- 主要输入：`--dir1`、`--dir2`（均含 images/ 与 masks/ 子目录）
- 主要输出（位于 `--save_dir`）：
  - `vggt.ply`：VGGT 点云
  - `target_transform.npy`：到目标坐标的刚体（含尺度）变换
  - `vggt_aligned.ply`：应用最佳变换后的点云
  - `<id>.obj`：由 Trellis 导出的重建网格（供后续 ICP 使用）
  - 若干日志/可视化文件（`cameras*.json` 等）

示例：

```bash
CUDA_VISIBLE_DEVICES=0 \
python 1_image_reg.py \
  --dir1 /path/to/dirA \
  --dir2 /path/to/dirB \
  --save_dir /work/initial_img_reg \
  --num_single_imgs 10
```

### 2) 2_fpfh_icp_initial.py — 基于 FPFH 的粗配准 + ICP 初配准

- 作用：以 `vggt.ply` 为目标、以重建网格（`<id>.obj`）采样点为源，先做 FPFH+FGR 粗配准，再做点到点 ICP 精化；应用 `target_transform.npy` 获得初始对齐。
- 前置产物：来自步骤 1 的 `vggt.ply`、`target_transform.npy`、`<id>.obj`
- 主要输出（位于 `--save_dir`）：
  - `aligned_source.ply`：初配准结果（点云）
  - `aligned_source_mesh.obj`：初配准后的网格
  - `T_source_to_target.npy`：源→目标的 4×4 变换矩阵

示例：

```bash
python 2_fpfh_icp_initial.py \
  --path /work/initial_img_reg \
  --save_dir /work/initial_icp_reg \
  --num_points 10000 \
  --icp_max_iter 10000
```

### 3) 3_vggt.py — 生成“实尺度更稳定”的 VGGT 点云

- 作用：同样从两路图像生成点云，但导出为 `vggt_real_scale.ply`，在尺度稳定性上更适合作为最终 ICP 的“目标点云”。
- 输出：`vggt_real_scale.ply`（保存在 `--save_dir`）

示例：

```bash
CUDA_VISIBLE_DEVICES=0 \
python 3_vggt.py \
  --dir1 /path/to/dirA \
  --dir2 /path/to/dirB \
  --save_dir /work/example \
  --num_single_imgs 10
```

### 4) 4_fpfh_icp_final.py — 最终尺度与位姿精配准

- 作用：以步骤 3 的 `vggt_real_scale.ply` 为目标点云；以步骤 2 的初配准网格为源（默认读取 `initial_icp_reg/aligned_source_mesh.*`），自动估计全局尺度并做 FPFH+FGR 粗配准 + ICP 精配准，导出最终对齐结果。
- 主要输出（位于 `--save_dir`）：
  - `aligned_recon.ply`：最终对齐的重建点云
  - `aligned_recon_mesh.ply`：最终对齐的重建网格
  - `T_source_to_target.npy`：最终源→目标变换

示例：

```bash
python 4_fpfh_icp_final.py \
  --path /work/example \
  --save_dir /work/example/final_icp_reg \
  --num_points 10000 \
  --icp_max_iter 10000
```

> 注意：脚本 4 默认读取 `initial_icp_reg/aligned_source_mesh.ply`。而脚本 2 的默认输出为 `aligned_source_mesh.obj`。若出现找不到文件，请将该网格另存为 `.ply` 或改名为脚本 4 期望的文件名。

---

## 一键串行示例（与 script.txt 对齐）

```bash
# 1) 估计相机/点云与初始变换
CUDA_VISIBLE_DEVICES=0 python 1_image_reg.py \
  --dir1 /path/to/dirA \
  --dir2 /path/to/dirB \
  --save_dir /work/initial_img_reg \
  --num_single_imgs 10

# 2) 初配准（FPFH+ICP）
python 2_fpfh_icp_initial.py \
  --path /work/initial_img_reg \
  --save_dir /work/initial_icp_reg

# 3) 生成更稳尺度的 VGGT 点云
CUDA_VISIBLE_DEVICES=0 python 3_vggt.py \
  --dir1 /path/to/dirA \
  --dir2 /path/to/dirB \
  --save_dir /work/example \
  --num_single_imgs 10

# 4) 最终精配准
python 4_fpfh_icp_final.py \
  --path /work/example \
  --save_dir /work/example/final_icp_reg
```

最终结果请查看：

- `/work/example/final_icp_reg/aligned_recon_mesh.ply`
- `/work/example/final_icp_reg/T_source_to_target.npy`

---

## 仅做“点云 ↔ 网格”的对齐（你已有 PCD 与重建网格）

如果你已经有：

- 目标点云：`target.ply`（例如来自传感器或 VGGT/其他算法）
- 源网格：`recon_mesh.(obj|ply)`（你的重建结果）

可以直接参考脚本 4 的流程：

1. 将目标点云命名为 `vggt_real_scale.ply` 放到某个目录，例如：`/work/example/`。
2. 准备一个目录 `/work/example/initial_icp_reg/`，把源网格放为 `aligned_source_mesh.ply`（如当前是 obj，可用 open3d/trimesh 另存为 ply）。
3. 运行脚本 4：

```bash
python 4_fpfh_icp_final.py \
  --path /work/example \
  --save_dir /work/example/final_icp_reg \
  --num_points 20000 \
  --icp_max_iter 5000
```

脚本会：

- 从网格中均匀采样点（Poisson disk）作为源点云
- 估计全局尺度，使源/目标的 90% 半径相近
- 计算 FPFH 特征并用 FGR 粗配准
- 用点到点 ICP 做精配准，导出最终对齐结果与 4×4 变换矩阵

若你还没有任何“初始对齐”，也可直接用 `2_fpfh_icp_initial.py`：

```bash
# 准备：
# /work/initial_img_reg/reconviagen.obj    # 你的源网格
# /work/initial_img_reg/vggt.ply           # 你的目标点云
# /work/initial_img_reg/target_transform.npy  # 若无，可创建单位矩阵：np.eye(4)

python 2_fpfh_icp_initial.py \
  --path /work/initial_img_reg \
  --save_dir /work/initial_icp_reg
```

---

## 对齐方法推荐（只做 Alignment 的建议）

- FPFH + Fast Global Registration（FGR）→ ICP 精配准
  - 先体素降采样（目标 5–10 万点），估计法线
  - FPFH 特征 + FGR 求初始位姿
  - ICP 建议用点到面（Point-to-Plane），并设置鲁棒核（Huber/Cauchy）与剔除外点阈值
- 尺度估计与单位统一
  - 在粗配准前对两集合做“半径或分位数尺度”匹配，避免尺度不一致导致收敛困难（脚本 2/4 已内置 90% 半径尺度）
- 采样与去噪
  - 网格→点云：Poisson disk 或均匀采样，保留 1–5 万点
  - 统计去噪（30 邻域、3σ）以剔除孤立点
- 提高鲁棒性（存在大量外点/遮挡时）
  - TEASER++（全局鲁棒位姿）、RANSAC on FPFH/SHOT、Go-ICP 或 Trimmed ICP
  - 若有颜色，可尝试 Color ICP；若有法线，建议点到面
- 细节建议
  - 统一坐标系（右手、单位米）
  - 初始平移/旋转可用 PCA 主轴或外参先验

---

## 常见问题

- 找不到 `initial_icp_reg/aligned_source_mesh.ply`
  - 由步骤 2 产生的是 `aligned_source_mesh.obj`，请另存为 `.ply` 或改名为脚本 4 期望名。
- ICP 不收敛或误对齐
  - 增大/减小 `--num_points`，调节 `--icp_max_iter`，或先做更强的粗配准（提高体素、放宽 FGR 距离阈值）。
- 尺度错误
  - 确保源/目标的单位一致；或开启脚本中的“基于半径的尺度估计”（脚本 2/4 已默认）。

---

如需把你的数据对齐到某一基准点云，只需准备“源网格（或采样点云）+ 目标点云”，按上文“仅做对齐”一节执行脚本 4 即可。

