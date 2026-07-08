# SpaceTools 评测部署手册（逐句执行）

目标：在服务器上从零部署 SpaceTools，跑通官方 `run_eval.sh` 的 9 个 benchmark 评测。
只做评测，不涉及训练，因此**不需要** `spacetools-sft` 环境。

> 说明：以下命令按顺序逐句执行即可。每个代码块可整体复制，也可逐行粘贴。
> 遇到 `#` 开头的是注释，可以不执行。

---

## 0. 前置条件

- Linux + NVIDIA GPU（A100 80GB 推荐；评测时工具 actor 会占用 GPU，见步骤 6 的说明）
- 已安装 conda（miniconda / anaconda）
- CUDA 12.x 驱动（driver 535+）
- 已安装 `git`、`git-lfs`、`wget`
- 磁盘：conda 环境 ~50GB + 模型 checkpoint ~30GB + benchmark 数据（自动下载）

先确认基础工具就位：

```bash
# 检查 conda / git / nvidia
conda --version
git --version
git lfs version || (echo "需要安装 git-lfs" && exit 1)
nvidia-smi
```

---

## 1. 克隆仓库（含子模块）

评测脚本在 `SpaceTools-RL` 子模块里，**必须**递归拉取子模块。

```bash
# 进入你想放代码的目录
cd /path/to/your/workspace

# 递归克隆（关键：--recurse-submodules）
git clone --recurse-submodules https://github.com/spacetools/SpaceTools.git
cd SpaceTools
```

如果已经克隆过但子模块是空的（`SpaceTools-RL/`、`SpaceTools-Toolshed/`、`SpaceTools-SFT/` 目录为空），补拉子模块：

```bash
cd /path/to/SpaceTools
git submodule update --init --recursive
```

验证子模块非空：

```bash
ls SpaceTools-RL/examples/toolshed/          # 应能看到 run_eval.sh
ls SpaceTools-Toolshed/install_tools/        # 应能看到 setup_tool_env.sh
```

---

## 2. 创建 RL 环境（评测主环境）

```bash
cd /path/to/SpaceTools

# 只创建 rl 环境（评测不需要 sft）
bash setup_envs.sh rl
```

> 注意：`setup_envs.sh` 里用了 `conda activate`。如果脚本报 “conda activate 无法使用”，
> 先在当前 shell 初始化 conda 再跑：
> ```bash
> eval "$(conda shell.bash hook)"
> bash setup_envs.sh rl
> ```

---

## 3. 编译安装 flash-attn（必须在 GPU 节点上）

flash-attn 需要在有 GPU + CUDA 的节点上现场编译，耗时约 20-45 分钟。

```bash
# 确保当前在 GPU 节点（能跑 nvidia-smi）
nvidia-smi

cd /path/to/SpaceTools
bash install_flash_attn.sh rl
```

编译后重新升级 cudnn（flash-attn 安装可能把它降级，sglang 0.5.6 需要 9.15+）：

```bash
eval "$(conda shell.bash hook)"
conda activate spacetools-rl
pip install nvidia-cudnn-cu12==9.16.0.29
conda deactivate
```

---

## 4. 验证 RL 环境

```bash
cd /path/to/SpaceTools
bash test_envs.sh
```

> `test_envs.sh` 会同时测 sft 和 rl。因为我们没建 sft 环境，sft 部分会报错，属正常。
> 只需确认 **spacetools-rl 部分** 输出：`verl OK`、`toolshed OK`、`ray=2.47.1`、`CUDA compute OK`。

单独只验证 rl 环境：

```bash
conda run -n spacetools-rl python -c "
import torch, transformers, verl, toolshed, ray
print('torch', torch.__version__)
print('transformers', transformers.__version__)
print('ray', ray.__version__)
print('cuda', torch.cuda.is_available(), torch.cuda.device_count())
print('verl OK / toolshed OK')
"
```

---

## 5. 创建各工具（Toolshed）conda 环境

评测时工具通过 Toolshed 实时调用，每类工具在自己的 conda 环境里。
`setup_tool_env.sh` 会从当前激活的环境探测 Python + Ray 版本，所以**先激活 `spacetools-rl`**。

```bash
eval "$(conda shell.bash hook)"
conda activate spacetools-rl
cd /path/to/SpaceTools/SpaceTools-Toolshed

# 逐个创建工具环境
source install_tools/setup_tool_env.sh spacetools-tool-roborefer roborefer
source install_tools/setup_tool_env.sh spacetools-tool-vlm       vlm
source install_tools/setup_tool_env.sh spacetools-tool-bbox      bbox
source install_tools/setup_tool_env.sh spacetools-tool-graspgen  graspgen

cd /path/to/SpaceTools
```

> `graspgen` 环境只有 BOP-ask Grasp（`bopgrasp`）benchmark 用到。
> 如果不跑 grasp 相关评测，可以先跳过 graspgen 这一行以节省时间。

---

## 6. 下载工具模型 checkpoint

评测里工具 actor 需要两个模型（训练数据集 / benchmark 数据由脚本自动从 HuggingFace 下载，无需手动）。

在仓库根目录建 `models/` 存放：

```bash
cd /path/to/SpaceTools
mkdir -p models
```

### 6.1 RoboRefer-8B-SFT（视觉 grounding）

```bash
# 方式 A：huggingface-cli（推荐）
conda run -n spacetools-rl pip install -U "huggingface_hub[cli]"
conda run -n spacetools-rl huggingface-cli download Zhoues/RoboRefer-8B-SFT \
    --local-dir models/RoboRefer-8B-SFT

# 方式 B：git lfs（二选一）
# git lfs install
# git clone https://huggingface.co/Zhoues/RoboRefer-8B-SFT models/RoboRefer-8B-SFT
```

### 6.2 depth_pro.pt（单目深度估计）

```bash
wget https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt -P models/
```

---

## 7. 下载待评测模型 checkpoint

评测对象可以是你自己训练的 checkpoint，也可以用官方发布的预训练 checkpoint。

```bash
cd /path/to/SpaceTools

# 官方预训练 checkpoint
conda run -n spacetools-rl huggingface-cli download siyich/spacetools-ckpt \
    --local-dir models/spacetools-ckpt
```

---

## 8. 设置环境变量

以下变量被评测脚本使用。建议用绝对路径。

```bash
cd /path/to/SpaceTools

export ROBOREFER_MODEL="$(pwd)/models/RoboRefer-8B-SFT"
export DEPTH_CHECKPOINT="$(pwd)/models/depth_pro.pt"

# sglang 子进程需要能找到 libcudart / libcudnn，必须设置 LD_LIBRARY_PATH
CONDA_PREFIX_RL="$(conda info --base)/envs/spacetools-rl"
export LD_LIBRARY_PATH="${CONDA_PREFIX_RL}/lib:${CONDA_PREFIX_RL}/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:${CONDA_PREFIX_RL}/lib/python3.11/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"

# 确认变量已设置
echo "ROBOREFER_MODEL=$ROBOREFER_MODEL"
echo "DEPTH_CHECKPOINT=$DEPTH_CHECKPOINT"
ls "$ROBOREFER_MODEL" && ls -l "$DEPTH_CHECKPOINT"
```

---

## 9. 运行评测

```bash
eval "$(conda shell.bash hook)"
conda activate spacetools-rl
cd /path/to/SpaceTools/SpaceTools-RL
```

### 9.1 全部 9 个 benchmark

```bash
ROBOREFER_MODEL="$ROBOREFER_MODEL" \
DEPTH_CHECKPOINT="$DEPTH_CHECKPOINT" \
    bash examples/toolshed/run_eval.sh /path/to/SpaceTools/models/spacetools-ckpt
```

### 9.2 只跑指定 benchmark

```bash
# 例：只跑 robospatial + bopgrasp + blinkdepth
bash examples/toolshed/run_eval.sh /path/to/SpaceTools/models/spacetools-ckpt \
    robospatial bopgrasp blinkdepth
```

benchmark key 对照：

| benchmark key | 论文指标 |
|---|---|
| `robospatial` | RoboSpatial (VQA, Vacant, Overall) |
| `reflocation`, `refplacement`, `refunseen` | RefSpatial (取平均) |
| `blinkdepth` | BLINK Relative Depth |
| `cvb2drelation` | CVBench 2D Relation |
| `cvb3ddepth` | CVBench 3D Depth |
| `boppose` | BOP-ask Pose |
| `bopgrasp` | BOP-ask Grasp (MACE + SR) |

---

## 10. GPU 占用说明（重要）

- 每个 Toolshed 工具 actor 会占用 GPU。以 8 卡节点为例，若起了 2 个 RoboRefer actor，
  只剩 6 卡给推理。若评测脚本内部对 GPU 数有假设导致报错，需相应调整脚本里的
  `n_gpus_per_node` 或工具 actor 数量。
- 先打开 `examples/toolshed/run_eval.sh` 通读一遍，确认它默认起哪些工具、需要几张卡：
  ```bash
  less SpaceTools-RL/examples/toolshed/run_eval.sh
  ```
- 若在 SLURM 上跑，参考 `SpaceTools-RL/examples/toolshed/README.md` 里的 wrapper 示例。

---

## 常见问题速查

| 现象 | 处理 |
|---|---|
| 子模块目录为空 | `git submodule update --init --recursive` |
| `conda activate` 报错 | 先执行 `eval "$(conda shell.bash hook)"` |
| sglang 子进程报 `libcudart.so.12 not found` | 检查步骤 8 的 `LD_LIBRARY_PATH` 是否设置 |
| sglang 启动报 cudnn 版本低 | `pip install nvidia-cudnn-cu12==9.16.0.29`（flash-attn 装完后重装一次） |
| numpy 版本冲突 | verl 需要 `numpy<2.0.0`；`setup_envs.sh` 已处理，若手动装了 toolshed 再 `pip install "numpy<2.0.0"` |
| 多节点 Ray worker 报 libcudart 缺失 | 远程节点也要 `export LD_LIBRARY_PATH=...`（Ray worker 继承远程节点环境，不继承 head） |

---

## 一句话流程回顾

1. `git clone --recurse-submodules`（或补 `git submodule update --init --recursive`）
2. `bash setup_envs.sh rl`
3. `bash install_flash_attn.sh rl` + 重装 cudnn
4. `bash test_envs.sh`（看 rl 部分）
5. 建 4 个工具环境（`setup_tool_env.sh`）
6. 下 RoboRefer-8B-SFT + depth_pro.pt
7. 下待评测 checkpoint
8. 设 `ROBOREFER_MODEL` / `DEPTH_CHECKPOINT` / `LD_LIBRARY_PATH`
9. `bash examples/toolshed/run_eval.sh <checkpoint> [benchmarks...]`
