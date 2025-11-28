## 多 GPU 并行分割流水线（scripts_para）

本目录提供“对象级重建 + 分割”的三阶段流水线，按对象目录粒度在多 GPU 上并行运行：
- PCD：由多帧深度与 RGB 反投影并聚合对象点云
- PRIORS：将点云重投影回每帧图像生成先验掩码（ROI）
- SAM：基于先验/box 使用 SAM2 做视频级掩码传播

### 目录结构
- `pipeline.py`：入口脚本；负责任务分配、多 GPU 调度与阶段编排
- `stage_pcd.py`：点云构建阶段（复用 `data/scripts/Preprocess_PCD.py` 的实现）
- `stage_priors.py`：先验掩码阶段（由点云重投影生成 `mask/*.png`）
- `stage_sam.py`：SAM2 分割阶段（输出 `d_818_geo_fused_masks/*.png`）
- `stage_extract.py`：从 scene 目录批量提取/组织对象目录（可用于把原始 `val/<scene_id>` 转为 `organize_with_objid/<obj_id>` 结构）
- `utils.py`：通用工具（排序、日志等）

### 先决条件
- Python 3.10+
- 依赖：torch、opencv-python、open3d、numpy、（可选）NVIDIA 驱动/CUDA、`nvidia-smi`
- 本仓库中工具路径默认：`/root/autodl-tmp/hubin/ml-cubifyanything`

### 数据组织（输入）
按对象目录组织，例如：`<base_dir>/<obj_id>/`，其中：
- `info.json`：每帧的相机内外参、corners、box_2d_rend 等
- `gt/<timestamp>/depth.png`：深度（mm）
- `wide/<timestamp>/image.png`：RGB 图
- （可选）`raw_jpg/*.jpg`：若存在则优先作为 SAM 输入帧

### 产物（输出）
- `pcds/<obj_id>.ply`：对象点云
- `mask/<timestamp>.png`：先验重投影掩码（可作为 ROI）
- `d_818_geo_fused_masks/<timestamp>.png`：SAM2 分割结果

### 快速开始
多 GPU 并行处理（含可选提取阶段）：
```bash
python /root/autodl-tmp/hubin/ml-cubifyanything/data/scripts_para/pipeline.py \
  --base_dir /root/autodl-tmp/hubin/ml-cubifyanything/data/organize_with_objid \
  --stages extract,pcd,priors,sam \
  --gpus 0,1 \
  --skip_existing
```

仅运行部分阶段或指定对象：
```bash
# 仅构建点云
python .../pipeline.py --stages pcd --gpus 0

# 指定对象列表
python .../pipeline.py --stages pcd,priors --gpus 0 --obj_ids 031df8...,78899f...
```

### 命令行参数
- `--base_dir`：对象根目录（默认仓库路径下的 `data/organize_with_objid`）
- `--stages`：逗号分隔的阶段列表，支持 `extract,pcd,priors,sam`
- `--gpus`：使用的 GPU ID 列表，如 `0,1,2`。不传则将自动检测；无 GPU 时走 CPU
- `--obj_ids`：只处理这些对象（逗号分隔）。不传则处理全部子目录
- `--max_depth`：PCD 阶段的最大深度（米），默认 10.0
- `--priors_radius`：先验投影时绘制小圆的半径（像素），默认 2
- `--priors_box_scale`：对 `box_2d_rend` 的 ROI 缩放，默认 1.0（不变）
- `--skip_existing`：已存在产物时跳过该阶段

### 数据流与阶段细节
0) EXTRACT（`stage_extract.py`）
   - 输入：scene 根目录（形如 `val/<scene_id>`），每个时间戳有 `*.gt/*.wide` 子目录
   - 步骤：遍历每个时间戳，读取 `instances.json` 与 GT 相机参数，按对象ID聚合，并软链/拷贝必要图像与深度到对象目录；写出 `info.json`
   - 输出：`<out_base>/<obj_id>/{wide,gt,info.json}` 结构

1) PCD（`stage_pcd.py`）
   - 输入：`info.json`、`gt/*/depth.png`（mm）、`wide/*/image.png`
   - 步骤：深度（mm→m）反投影到相机坐标，再乘以相机→世界的 4×4 齐次变换；
           使用 `corners` 在世界系构建 AABB 做包围盒过滤；累积多帧点云并写出 PLY。
   - 输出：`pcds/<obj_id>.ply`

2) PRIORS（`stage_priors.py`）
   - 输入：`pcds/<obj_id>.ply`、`wide/*/image.png`、`info.json`（用于 K、RT、box_2d_rend）
   - 步骤：将点云投影到每帧图像坐标（仅保留 Z>0），在像素处绘制半径为 `--priors_radius` 的圆点；
           若配置 `--priors_box_scale`，对 `box_2d_rend` 做 ROI 裁切。
   - 输出：`mask/<timestamp>.png`

3) SAM（`stage_sam.py`）
   - 输入：图像帧目录（优先 `raw_jpg`，否则 `wide`）、`info.json`、（可选）`mask/*` 作为 ROI
   - 步骤：使用 `info.json` 中的 `box_2d_rend` 初始化 `obj_id=0` 的跟踪对象；
           若第 0 帧存在 `mask`，按与所有 box 的 IoU 选择目标；传播过程中对 ROI 外 logits 下压；
           每 20 帧打印一次进度。
   - 输出：`d_818_geo_fused_masks/<timestamp>.png`

### 多 GPU 并行策略
- 以“对象目录”为最小粒度：将对象列表均分到各 GPU 子进程，子进程内部按对象串行执行所选阶段
- 显式设置 `--gpus 0,1,...` 控制使用的 GPU；未设置时自动探测（先 `nvidia-smi -L` 再 `torch.cuda.device_count()`）
- 无 GPU 时自动退化为 CPU（性能较慢，但流程仍可运行）

### 日志规范（整齐对齐）
日志格式：`time | LEVEL | pid=xxxxx | gpu=G | obj=ID | stage=NAME | logger | message`

示例：
```
13:47:41 | INFO  | pid=613376 | gpu=0 | obj=031df8... | stage=pipeline | worker     | start stages=pcd,priors,sam
13:47:41 | INFO  | pid=613376 | gpu=- | obj=031df8... | stage=pcd      | stage_pcd  | start max_depth=10.000
13:47:41 | INFO  | pid=613376 | gpu=- | obj=031df8... | stage=priors   | stage_priors | done out_dir=.../mask
```

### 常见问题
- CUDA 初始化警告（无 GPU 时）：
  - 本 pipeline 已避免在无设备时调用 CUDA 探测；若仍需强制 CPU，请不要传 `--gpus`，或设置 `CUDA_VISIBLE_DEVICES=""`
- 只处理部分对象：传 `--obj_ids` 逗号分隔的列表
- 恢复/断点继续：传 `--skip_existing`，已完成的阶段会自动跳过

### 性能建议
- PCD 阶段主要受磁盘与反投影开销影响，可适当增大 `--max_depth` 或限制帧数以提速
- PRIORS 半径过大可能导致 ROI 过粗；建议在 1~3 区间试验
- SAM 阶段建议使用高显存 GPU；若需更高速度，减少输入帧或帧间 stride

### 扩展点
- 将 `mask` 与 `d_818_geo_fused_masks` 结合做后融合
- 支持多对象同时分割（目前默认选择单对象 `obj_id=0`）
- 输出写入 parquet/npz 用于后续训练/评估


