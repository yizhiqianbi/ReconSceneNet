## 使用 Ansible 在多机并发运行流水线（extract → pcd → priors → sam）

通过无代理 SSH 的 Ansible，将本目录代码同步到多台远端主机，并在每台主机上调用 `pipeline.py`。每台主机内部按 GPU 列表并行、以“对象目录”为最小粒度切片处理。

### 目录结构
- `ansible.cfg`：Ansible 基础配置（并发、超时、日志回调等）
- `inventory/hosts.ini`：主机清单与主机变量（如 `gpus`、`ansible_user`、`ansible_port`）
- `group_vars/all.yml`：全局变量（`base_dir`、`stages`、`remote_project_dir` 等）
- `roles/common`：通用依赖安装与（可选）虚拟环境、pip 依赖
- `roles/pipeline`：代码同步（rsync）与运行 `pipeline.py`
- `site.yml`：入口 playbook（依次执行 `common` 和 `pipeline` 角色）
- `pipeline.py`, `stage_*.py`, `utils.py`：流水线本体（被同步到远端并执行）

---

### 先决条件
- 控制端：安装 Ansible（建议 2.10+），可直连各目标主机 SSH；免密登录更佳
- 被控端：具备 `python3`、`pip`、`rsync`；`roles/common` 会自动安装这些必需包
- 可选 GPU：若使用 GPU，需要 `nvidia-smi` 可用；未检测到 GPU 时自动退化为 CPU

---

### 准备
1) 编辑主机清单 `inventory/hosts.ini`
```ini
[targets]
# 示例：
# 4090-01 ansible_host=130.250.187.146 ansible_user=csz ansible_port=2022 gpus=0,1
4090-02 ansible_host=130.250.187.142 ansible_user=csz ansible_port=2022
4090-03 ansible_host=130.250.187.136 ansible_user=csz ansible_port=2022 gpus=0
```

2) 根据需要调整全局变量 `group_vars/all.yml`
- `base_dir`：对象根目录（远端本地路径），例如数据的 `<obj_id>/` 目录父级
- `stages`：要运行的阶段（逗号分隔）：`extract,pcd,priors,sam`
- `skip_existing`：是否跳过已有产物
- `remote_project_dir`：将本目录同步到远端的目标目录
- `use_venv`/`venv_path`：启用并使用虚拟环境
- `pip_requirements`：虚拟环境/系统环境需安装的 Python 包列表
- `external_repo_root`：外部依赖仓库的远端路径（被 `stage_*` 使用）
- `gpus`、`obj_ids`：可在主机级覆盖，细化每台机器的 GPU 与处理对象子集

主机变量覆盖示例（写在 `hosts.ini` 同一行）：
```ini
4090-02 ansible_host=... ansible_user=... gpus=0,1 obj_ids=abc123,def456
```

---

### 一键运行
```bash
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -f 20
```
- `-f 20` 等价于 `ansible.cfg` 中的 `forks=20`，控制“控制端到主机”的并发
- 每台被控主机内部会按其 `gpus`（或自动探测）并行，均分对象列表

只对部分主机执行：
```bash
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -l 4090-02,4090-03
```

覆盖变量（不改文件，临时指定阶段/对象/并发）：
```bash
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml \
  -e "stages=pcd,priors" -e "skip_existing=true" -e "gpus=0,1"
```

---

### Tags（按需执行部分步骤）
- `deps`：仅安装依赖/创建 venv/安装 pip 包（`roles/common`）
- `sync`：仅同步代码到远端（`roles/pipeline` 中的 rsync）
- `run`：仅构建命令并在远端运行 `pipeline.py`

示例：
```bash
# 仅同步代码
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -t sync

# 仅安装依赖
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -t deps
```

---

### 工作原理（关键任务）
1) `roles/common/tasks/main.yml`
   - 确保安装：`python3`、`python3-pip`、`rsync`
   - 当 `use_venv: true` 时创建虚拟环境，并在有 `pip_requirements` 时安装依赖

2) `roles/pipeline/tasks/main.yml`
   - 创建 `remote_project_dir`
   - 使用 `synchronize`（rsync）同步当前 Ansible 目录到远端，排除 `inventory`、`group_vars`、`roles`、`ansible.cfg`、`site.yml` 等
   - 构建远端执行命令：
     ```
     {{ python_bin }} {{ remote_project_dir }}/pipeline.py \
       --base_dir {{ base_dir }} --stages {{ stages }} \
       [--gpus {{ gpus }}] [--obj_ids {{ obj_ids }}] [--skip_existing]
     ```
   - 在远端 `{{ remote_project_dir }}` 下执行，使用 `CUDA_VISIBLE_DEVICES={{ gpus }}`（若定义）

---

### 并行与数据切片策略
- 跨主机：在 `inventory/hosts.ini` 中列出多台主机，可对不同主机设置不同 `obj_ids` 子集实现数据并行
- 单主机内：按 `gpus` 列表个数派生子进程（每个 GPU 一个子进程）；未指定时自动探测 GPU；无 GPU 则走 CPU
- 对象列表：默认遍历 `base_dir` 下的子目录作为对象；也可用 `--obj_ids` 精确指定

---

### 常见问题（FAQ）
- GPU 不可见/数量为 0：
  - 在 `hosts.ini` 中显式指定 `gpus=0,1`；或确保远端 `nvidia-smi` 可用
  - 容器环境下检查驱动与设备映射；必要时传递 `--gpus all`
- 外部仓库路径不存在：
  - `external_repo_root` 必须在远端存在；否则 `stage_pcd.py`/`stage_sam.py` 的导入会失败
- 依赖安装缓慢或受限：
  - 可先手动在远端安装依赖，或把 `pip_requirements` 留空，仅使用系统 Python 环境
- 强制重算而非跳过：
  - 把 `skip_existing: false` 写入变量或运行时 `-e "skip_existing=false"`
- 超时/连接问题：
  - 调整 `ansible.cfg` 的 `timeout`、`forks`；或在命令中临时覆盖 `-f N`

---

### 命令速查（Cheatsheet）
```bash
# 全量运行（使用全局变量）
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -f 20

# 限定主机 + 临时修改阶段
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -l 4090-02 -e "stages=pcd,priors"

# 仅同步代码
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -t sync

# 指定对象子集
ansible-playbook -i /root/csz/code/Lasa1M/PreProcess/ansible/inventory/hosts.ini \
  /root/csz/code/Lasa1M/PreProcess/ansible/site.yml -e "obj_ids=abc123,def456"
```

---

### 参考
- Ansible 官方项目 README：<https://github.com/ansible/ansible?tab=readme-ov-file>

