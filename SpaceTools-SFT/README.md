# SpaceTools-SFT

[![Paper](https://img.shields.io/badge/Paper-arXiv-red)](https://arxiv.org/abs/2512.04069)
[![Parent Repo](https://img.shields.io/badge/Parent_Repo-SpaceTools-blue)](https://github.com/spacetools/SpaceTools)

This repository contains the SFT (Supervised Fine-Tuning) component of [SpaceTools](https://github.com/spacetools/SpaceTools), a tool-augmented spatial reasoning system for VLMs. It is a fork of [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) v0.9.5-dev with minimal modifications for SpaceTools compatibility.

> This repo is intended to be used as a submodule of the [SpaceTools](https://github.com/spacetools/SpaceTools) parent repository. See the parent repo for full pipeline instructions.

---

## Changes from Upstream LLaMA-Factory

Only one code change:

- **Conv3D compatibility patch** (`src/llamafactory/model/loader.py`): Downgraded torch 2.9.x Conv3D error to a warning for Qwen2.5-VL training compatibility. See [pytorch#166122](https://github.com/pytorch/pytorch/issues/166122).

All other LLaMA-Factory functionality is unchanged.

---

## SpaceTools Scripts

```
scripts/spacetools/
├── run_sft.sh                  # SFT: data download, training, checkpoint fix
└── analysis/
    └── balance_dataset.py      # Dataset balancing utility
```

### `run_sft.sh`

End-to-end SFT training: downloads data from HuggingFace, injects tool schemas into system prompts, runs full fine-tuning on Qwen2.5-VL, and applies checkpoint fixes for downstream RL.

**Versions:**
- `v1` — Reasoning only (11 tools, ~7000 samples). Filters robot-tool samples.
- `v2` — Full pipeline (17 tools, ~7900 samples). Includes robot grasp/pickplace.

**Required environment variables:**

| Variable | Description |
|---|---|
| `TOOL_CONFIG` | Path to toolshed YAML config (from `verl/examples/toolshed/toolshed_v{1,2}_config.yaml`) |

**Optional environment variables:**

| Variable | Default | Description |
|---|---|---|
| `BASE_MODEL` | `Qwen/Qwen2.5-VL-3B-Instruct` | Base VLM to fine-tune |
| `VERSION` | `v1` | `v1` (reasoning) or `v2` (full) |
| `OUTPUT_DIR` | `experiments/sft_<version>_<timestamp>` | Output directory |
| `MAX_STEPS` | `3000` | Training steps |
| `NUM_GPUS` | `8` | Number of GPUs |

**Usage:**

```bash
conda activate spacetools-sft

# V1: reasoning-only SFT (run from LLaMA-Factory/)
VERSION=v1 TOOL_CONFIG=../verl/examples/toolshed/toolshed_v1_config.yaml \
    bash scripts/spacetools/run_sft.sh

# V2: full SFT (with robot tools)
VERSION=v2 TOOL_CONFIG=../verl/examples/toolshed/toolshed_v2_config.yaml \
    bash scripts/spacetools/run_sft.sh
```

**Output:** `$OUTPUT_DIR/sft_checkpoint/` — a model directory ready for RL training.

### Checkpoint Fixes

The script automatically applies two fixes to the SFT checkpoint:

1. **Removes `text_config` from `config.json`**: LLaMA-Factory (with transformers 4.57.1) writes a `text_config` section that causes sglang to resolve `model_type` as `qwen2_5_vl_text` instead of `qwen2_5_vl`.

2. **Replaces `preprocessor_config.json`**: The `Qwen2VLImageProcessorFast` written by LLaMA-Factory produces different image token counts than the vision encoder expects. The script copies the base model's original preprocessor config.

### `balance_dataset.py`

Utility for analyzing and rebalancing SFT datasets by question type (yes/no, point, bounding box). Supports system prompt replacement, tool schema injection, image path validation, and redundant `<think>` block cleanup.

```bash
python scripts/spacetools/analysis/balance_dataset.py data/train.json \
    --system-prompt default \
    --tool-config ../../verl/examples/toolshed/toolshed_v1_config.yaml \
    --balance none
```

---

## Environment

Uses the `spacetools-sft` conda environment. See the [parent repo setup guide](https://github.com/spacetools/SpaceTools/blob/main/docs/SETUP.md).

Key dependencies: `torch==2.9.1`, `transformers==4.57.1`, `deepspeed`, `flash-attn`.

**Important:** Do NOT use `torchrun` directly. LLaMA-Factory spawns its own `torchrun` internally. Use:
```bash
FORCE_TORCHRUN=1 python -m llamafactory.cli train config.yaml
```

---

## Acknowledgment

This repository is built on [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) by Yaowei Zheng et al. We thank the LLaMA-Factory team for their excellent training framework.

```bibtex
@inproceedings{zheng2024llamafactory,
    title={LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models},
    author={Yaowei Zheng and Richong Zhang and Junhao Zhang and Yanhan Ye and Zheyan Luo and Zhangchi Feng and Yongqiang Ma},
    booktitle={Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 3: System Demonstrations)},
    year={2024},
    publisher={Association for Computational Linguistics},
    url={http://arxiv.org/abs/2403.13372}
}
```

## Citation

```bibtex
@misc{chen2025spacetoolstoolaugmentedspatialreasoning,
    title={SpaceTools: Tool-Augmented Spatial Reasoning via Double Interactive RL},
    author={Siyi Chen and Mikaela Angelina Uy and Chan Hee Song and Faisal Ladhak and Adithyavairavan Murali and Qing Qu and Stan Birchfield and Valts Blukis and Jonathan Tremblay},
    year={2025},
    eprint={2512.04069},
    archivePrefix={arXiv},
    primaryClass={cs.CV},
    url={https://arxiv.org/abs/2512.04069}
}
```
