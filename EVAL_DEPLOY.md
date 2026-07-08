# SpaceTools 评测部署手册（2×A100 实战版，逐句执行）

目标：在 **2×A100(80GB) 单节点服务器**上从零部署 SpaceTools，跑通评测。
只做评测，不涉及训练，因此**不需要** `spacetools-sft` 环境。

本手册针对 2 卡机器，使用定制脚本 `run_eval_2gpu.sh`（官方 `run_eval.sh` 默认按 8 卡布局，2 卡会卡住）。

> 说明：命令按顺序逐句执行。每个代码块可整体复制，也可逐行粘贴。`#` 开头是注释。
> 全文把仓库根目录记作 `$REPO`，请先设好：`export REPO=/path/to/spaceTools`

---

## 0. 前置条件与已知兼容性

- 硬件：2×A100(80GB) 单节点
- 驱动：**535.x（`nvidia-smi` 显示 CUDA 12.2）即可**。官方要求 driver 535+，535.230 达标。
  torch 2.9.1 自带 CUDA runtime，靠驱动 + cuda-compat 向前兼容，**驱动 12.2 跑 12.x runtime 没问题**。
- 已安装 conda、`git`、`git-lfs`、`wget`
- 磁盘：conda 环境 ~50GB + 模型 ~30GB + benchmark 数据（自动下载）

检查基础工具：

```bash
conda --version
git --version
git lfs version || echo "需要安装 git-lfs"
nvidia-smi        # 看 GPU 数量与驱动版本
```

---

## 1. 克隆仓库（从你自己的仓库，无需 submodule）

本仓库已把三个子目录（RL/SFT/Toolshed）**内联为普通文件**，克隆后开箱即用，
**不需要** `--recurse-submodules`。

```bash
git clone https://github.com/1320007169/spaceTools.git
cd spaceTools
export REPO="$(pwd)"

# 验证子目录是真实文件
ls SpaceTools-RL/examples/toolshed/run_eval_2gpu.sh   # 2 卡评测脚本
ls SpaceTools-Toolshed/install_tools/setup_tool_env.sh
```

若已克隆过、要更新到最新：

```bash
cd "$REPO"
git pull origin main
```

---

## 2. 初始化 conda（关键：避免 "run conda init" 报错）

`setup_envs.sh` 内部用了 `conda activate`。若当前 shell 没初始化 conda，会报
`CommandNotFoundError: Your shell has not been properly configured to use 'conda activate'`
或 `run conda init before conda activate`。

**每次新开终端，先执行这一行**让 `conda activate` 可用：

```bash
eval "$(conda shell.bash hook)"
```

（一劳永逸可选：`conda init bash && source ~/.bashrc`，之后新终端自动生效。）

---

## 3. 创建 RL 环境（评测主环境）

```bash
eval "$(conda shell.bash hook)"    # 确保 conda 已初始化
cd "$REPO"
bash setup_envs.sh rl              # 只建 rl，评测用不到 sft
```

> 若中途报过 conda 相关错、中断过：先执行第 2 步的 `eval` 再**重跑** `bash setup_envs.sh rl`。
> conda 建环境是幂等的，已建部分会跳过，继续补装 pip 包，不会装坏。

---

## 4. 编译安装 flash-attn（必须在 GPU 节点，20-45 分钟）

评测脚本用了 `attn_implementation=flash_attention_2`，flash-attn 是硬依赖。
它现场编译；无 nvcc 时脚本会自动 `conda install cuda-toolkit=12.8`（编译用 12.8 toolkit
可比驱动 12.2 新，运行时靠向前兼容，没问题）。

```bash
nvidia-smi                 # 确认在 GPU 节点
cd "$REPO"
bash install_flash_attn.sh rl

# flash-attn 可能把 cudnn 降级，装完重新升级
eval "$(conda shell.bash hook)"
conda activate spacetools-rl
pip install nvidia-cudnn-cu12==9.16.0.29
conda deactivate
```

---

## 5. 创建 4 个工具环境（全部必需）

评测无论跑哪个 benchmark，Toolshed 都会一次性拉起全部工具 actor
（roborefer/vlm/sam2/depth/bbox/vision_ops/grasp）。**缺任一环境 toolshed 起不来**，
所以 4 个都要建。`setup_tool_env.sh` 从当前激活环境探测 Python+Ray，**先激活 rl**。

```bash
eval "$(conda shell.bash hook)"
conda activate spacetools-rl
cd "$REPO/SpaceTools-Toolshed"

source install_tools/setup_tool_env.sh spacetools-tool-roborefer roborefer
source install_tools/setup_tool_env.sh spacetools-tool-vlm       vlm
source install_tools/setup_tool_env.sh spacetools-tool-bbox      bbox
source install_tools/setup_tool_env.sh spacetools-tool-graspgen  graspgen

cd "$REPO"
```

---

## 6. 下载模型与 checkpoint

benchmark 数据由评测脚本自动从 HuggingFace 下载，无需手动。
只需手动下 2 个工具模型 + 1 个待评测 checkpoint。

```bash
cd "$REPO"
mkdir -p models
conda run -n spacetools-rl pip install -U "huggingface_hub[cli]"

# RoboRefer-8B-SFT（视觉 grounding 工具）
conda run -n spacetools-rl huggingface-cli download Zhoues/RoboRefer-8B-SFT \
    --local-dir models/RoboRefer-8B-SFT

# depth_pro.pt（深度估计）
wget https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt -P models/

# 待评测 checkpoint（官方预训练；或换成你自己的）
conda run -n spacetools-rl huggingface-cli download siyich/spacetools-ckpt \
    --local-dir models/spacetools-ckpt
```

---

## 7. 验证环境（官方脚本 + 补测漏项）

官方 `test_envs.sh` 只测 sft/rl 主环境的核心 import，**不测 flash-attn、sglang、工具环境**，
不完整。分两层验证：

```bash
# 第 1 层：官方脚本(会连带测 sft，报错忽略；只看 spacetools-rl 段)
cd "$REPO"
bash test_envs.sh 2>&1 | sed -n '/Testing spacetools-rl/,/Version alignment/p'
```

```bash
# 第 2 层：补测官方脚本漏掉的关键项
conda run -n spacetools-rl python -c "import flash_attn; print('flash-attn', flash_attn.__version__)"
conda run -n spacetools-rl python -c "import sglang; print('sglang OK')"

# 4 个工具环境都能 import toolshed
for env in roborefer vlm bbox graspgen; do
  echo "--- spacetools-tool-$env ---"
  conda run -n spacetools-tool-$env python -c "import toolshed; print('OK')" 2>&1 | tail -1
done
```

全部打印 OK / 版本号，才算环境就绪。

---

## 8. 设置环境变量

```bash
cd "$REPO"
export ROBOREFER_MODEL="$REPO/models/RoboRefer-8B-SFT"
export DEPTH_CHECKPOINT="$REPO/models/depth_pro.pt"

# sglang 子进程需要找到 libcudart / libcudnn，必须设置
CONDA_PREFIX_RL="$(conda info --base)/envs/spacetools-rl"
export LD_LIBRARY_PATH="${CONDA_PREFIX_RL}/lib:${CONDA_PREFIX_RL}/lib/python3.11/site-packages/nvidia/cuda_runtime/lib:${CONDA_PREFIX_RL}/lib/python3.11/site-packages/nvidia/cudnn/lib:${LD_LIBRARY_PATH:-}"

echo "$ROBOREFER_MODEL"; ls "$ROBOREFER_MODEL" >/dev/null && echo "roborefer OK"
echo "$DEPTH_CHECKPOINT"; ls -l "$DEPTH_CHECKPOINT"
```

---

## 9. 运行评测（2 卡专用脚本）

用 `run_eval_2gpu.sh`（GPU0 跑全部工具 ~0.9 卡，GPU1 跑推理；`NUM_GPUS=2 EVAL_GPUS=1` 已是默认）。

```bash
eval "$(conda shell.bash hook)"
conda activate spacetools-rl
cd "$REPO/SpaceTools-RL"
```

### 9.1 先跑最轻的 benchmark 验证能否跑通

```bash
bash examples/toolshed/run_eval_2gpu.sh "$REPO/models/spacetools-ckpt" blinkdepth
```

### 9.2 跑通后，运行全部 9 个 benchmark

```bash
bash examples/toolshed/run_eval_2gpu.sh "$REPO/models/spacetools-ckpt"
```

### 9.3 只跑指定 benchmark

```bash
bash examples/toolshed/run_eval_2gpu.sh "$REPO/models/spacetools-ckpt" \
    robospatial cvb2drelation cvb3ddepth
```

benchmark key：`robospatial` `reflocation` `refplacement` `refunseen`
`blinkdepth` `cvb2drelation` `cvb3ddepth` `boppose` `bopgrasp`

结果输出在 `$REPO/experiments/eval_v1_<ckpt名>_<时间戳>/`。

---

## 常见问题速查

| 现象 | 处理 |
|---|---|
| `run conda init before conda activate` | 先执行 `eval "$(conda shell.bash hook)"` 再重跑脚本 |
| `setup_envs.sh` 中途中断 | 初始化 conda 后重跑，幂等，会继续补装 |
| flash-attn 编译报错 | 与 CUDA 版本无关，多为工具链问题；保存日志排查 |
| sglang 子进程 `libcudart.so.12 not found` | 检查第 8 步 `LD_LIBRARY_PATH` |
| sglang 报 cudnn 版本低 | `pip install nvidia-cudnn-cu12==9.16.0.29`（flash-attn 装完后重装一次） |
| Ray 起不来 / 卡在分配 GPU | 用 `run_eval_2gpu.sh` 而非 `run_eval.sh`；确认没有别的进程占卡 |
| 评测 OOM | 减少并发（脚本已保守配置）；确认 2 卡无其他负载 |
| 工具环境缺失导致 toolshed 起不来 | 4 个 `spacetools-tool-*` 环境必须都建（第 5 步） |

---

## 一句话流程回顾

1. `git clone`（自己的仓库，无需 submodule）
2. `eval "$(conda shell.bash hook)"` 初始化 conda
3. `bash setup_envs.sh rl`
4. `bash install_flash_attn.sh rl` + 重装 cudnn
5. 建 4 个工具环境（`setup_tool_env.sh`）
6. 下 RoboRefer-8B-SFT + depth_pro.pt + 待评测 checkpoint
7. 验证：`test_envs.sh` + 补测 flash-attn/sglang/工具环境
8. 设 `ROBOREFER_MODEL` / `DEPTH_CHECKPOINT` / `LD_LIBRARY_PATH`
9. `bash examples/toolshed/run_eval_2gpu.sh <ckpt> [benchmarks...]`
