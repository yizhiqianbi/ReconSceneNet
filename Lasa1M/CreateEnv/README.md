### CreateEnv 使用说明

本目录提供两种批量配置 conda 的方式：

- `setup_conda.sh`: 在本机一次性完成 conda 注入、持久化初始化、基础配置，以及可选按 `environment.yml` 创建/更新环境。
- `conda_init.yml`: 通过 Ansible 在多台远程主机批量完成相同操作。

#### 1) 本机一键脚本

```bash
bash /root/csz/code/CreateEnv/setup_conda.sh
```

可用环境变量覆盖默认值：

```bash
CONDA_ROOT=/root/csz/code/Anaconda3 \
SHELL_NAME=bash \
ENV_YML=/root/csz/code/Lasa1M/PreProcess/ansible/environment.yml \
ENV_NAME=LASA1M \
bash /root/csz/code/CreateEnv/setup_conda.sh
```

脚本行为：
- 清理 `.bashrc` 旧的 conda initialize 残留并修正历史路径 `Base -> Anaconda3`。
- 注入当前会话（`conda hook` 优先，退回 `conda.sh`）。
- `conda init` 并写入 `~/.bashrc`（幂等）。
- 基础配置：`auto_activate_base=true`、添加 `conda-forge`、`channel_priority=flexible`。
- 若存在 `ENV_YML`，创建或更新并激活 `ENV_NAME` 环境。

#### 2) Ansible 多机

1) 准备 `inventory`，目标组名为 `targets`。

2) 执行：

```bash
ansible-playbook -i inventory /root/csz/code/CreateEnv/conda_init.yml -b -K
```

可覆盖变量：

```bash
ansible-playbook -i inventory /root/csz/code/CreateEnv/conda_init.yml \
  -e conda_root=/root/csz/code/Anaconda3 \
  -e shell_name=bash \
  -e env_yml="/home/USER/lasa1m-preprocess/PreProcess/ansible/environment.yml" \
  -e env_name=LASA1M
```

#### 验证

```bash
conda --version && which conda && conda info --envs
```


