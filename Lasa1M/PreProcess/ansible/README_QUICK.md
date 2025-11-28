### Ansible 快速使用（多机多 GPU 流水线）

本目录提供多机并发 + 每机多 GPU 的数据处理流水线。典型阶段包含：extract → pcd → priors → sam，以及独立的 vlm 评估阶段。

### 目录与角色
- `inventory/hosts.ini`: 主机清单（每台主机可配置 `gpus=0,1,2,3`）
- `group_vars/all.yml`: 全局变量（`base_dir`、`stages`、`gpus`、`extract_to`、`vlm_*` 等）
- `roles/common`: 依赖安装、可选 venv、PyTorch CUDA
- `roles/pipeline`: 同步代码、运行 `pipeline.py`
- `roles/vlm_score`: 专用于运行 `vlm` 阶段
- `site.yml`: 通用入口（可运行多阶段）
- `site_vlm.yml`: 仅运行 VLM 阶段

### 准备
1) 配置主机清单（可为每台主机指定 GPU 列表）：
```ini
[targets]
4090-01 ansible_host=... ansible_user=csz ansible_port=2022 gpus=0,1,2,3
4090-02 ansible_host=... ansible_user=csz ansible_port=2022 gpus=0,1,2,3
```
2) 根据数据路径调整全局变量 `group_vars/all.yml`：
- `base_dir`、`scenes_dir`、`extract_from`、`extract_to`
- `stages`（可在命令行用 `-e` 临时覆盖）
- VLM 独有：`vlm_scenes_dir`、`vlm_model_id`、`vlm_device`、`vlm_out_dir_name`（可选 `vlm_prompt_file`）

### 一键运行
- 全流程（示例）：
```bash
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -f 20
```
- 仅 VLM 阶段：
```bash
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site_vlm.yml -f 10 -vv
```
- 临时覆盖变量（示例：只跑 PCD 与 PRIORS、限定 GPU）：
```bash
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml \
  -e "stages=pcd,priors" -e "gpus=0,1"
```

### 并行与分片策略（核心）
- 跨主机分片：按主机顺序对场景轮询切片（host0 处理索引 0、N、2N...）。
- 单机内并行：按 `gpus` 列表均分子集，每个 GPU 起一进程，进程内串行处理分配的场景。
- 无 GPU 时自动降级为 CPU（速度较慢）。

### 阶段产出位置（默认）
- PCD：`<obj_dir>/pcds/<obj_id>.ply`，以及 `mask/<timestamp>.png`
- SAM：`<obj_dir>/d_818_geo_fused_masks/<timestamp>.png`
- RAW_JPG：`<obj_dir>/raw_jpg/<timestamp>.jpg`
- VLM：
  - `.../<out_dir_name>/masked_image/*.png`
  - `.../<out_dir_name>/masked_image_score/*.json`（仅保留模型返回 JSON；覆盖写入）

### 监控（快照）
```bash
# 是否仍在跑（匹配某阶段）
ansible -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini targets \
  -m shell -a 'pgrep -af "pipeline.py.*--stages[ =,]*pcd" || true'

# GPU 利用率
ansible -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini targets \
  -m shell -a 'nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader'

# VLM 产出 JSON 数量（示例路径按需修改）
ansible -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini targets \
  -m shell -a 'find ~/public-data/CA-1M/by_obj_id/scenes -type f -path "*/vlm_eval/masked_image_score/*.json" | wc -l'
```

### 仅终止某阶段（示例：VLM）
```bash
# 预览将被结束的进程
ansible -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini targets \
  -m shell -a 'pgrep -f "pipeline.py.*--stages[ =,]*vlm" -a || true'

# 结束 VLM 相关 pipeline 及子进程（不影响其它阶段）
ansible -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini targets -m shell -a '
PIDS=$(pgrep -f "pipeline.py.*--stages[ =,]*vlm" || true)
if [ -z "$PIDS" ]; then echo "no vlm pipeline"; exit 0; fi
for PID in $PIDS; do pkill -TERM -P "$PID" || true; kill -TERM "$PID" || true; done; sleep 2;
for PID in $PIDS; do pkill -KILL -P "$PID" || true; kill -KILL "$PID" || true; done;
pgrep -f "pipeline.py.*--stages[ =,]*vlm" -a || echo "vlm pipelines cleared"'
```

### 常见变量（`group_vars/all.yml`）
- 通用：`base_dir`、`scenes_dir`、`extract_from`、`extract_to`、`stages`、`gpus`
- PCD：`max_depth`（在 `pipeline.py` 中作为参数）
- VLM：`vlm_scenes_dir`、`vlm_model_id`、`vlm_device`、`vlm_out_dir_name`、（可选）`vlm_prompt_file`
- CA-1M-Filter：`ca1m_filter_*`（见文件内注释）

### 提示
- 建议使用 `tmux`/`screen` 运行 playbook，避免控制端断线丢会话。
- 本仓库的 `roles/pipeline` 与 `roles/vlm_score` 默认以异步方式运行远端任务（超时 120 小时，轮询 120 秒）。
- 若需要临时只同步代码或只装依赖，可使用 tags：`-t sync`、`-t deps`。


