#!/usr/bin/env python3
"""balance_dataset.py

Given a dataset JSON file following the Robospatial QA format (each entry is a dict
with keys including ``question_type`` and ``ground_truth``), create a balanced
subset containing the same number of examples for:
  1. yes-no questions whose ground-truth answer is *Yes*
  2. yes-no questions whose ground-truth answer is *No*
  3. point questions
  4. bounding_box questions

The size of all four buckets is the minimum bucket size in the source file.

Usage
-----
# Keep all samples, no balancing:
$ python scripts/spacetools/analysis/balance_dataset.py data/train.json --balance none

# Replace system prompt with default:
$ python scripts/spacetools/analysis/balance_dataset.py data/train.json \
    --system-prompt default --balance none --image-root /path/to/images

# Inject tool schemas from a YAML config:
$ python scripts/spacetools/analysis/balance_dataset.py data/train.json \
    --system-prompt default \
    --tool-config ../../verl/examples/toolshed/toolshed_v1_config.yaml \
    --balance none --image-root /path/to/images

# Balance by minimum bucket size, subsample to 500:
$ python scripts/spacetools/analysis/balance_dataset.py data/train.json \
    --system-prompt default \
    --tool-config ../../verl/examples/toolshed/toolshed_v1_config.yaml \
    --balance min --max-sample 500 --image-root /path/to/images

The script writes the balanced dataset next to the source file with an added
suffix ``_balance`` before the file extension, e.g. ``data/train_0_balance.json``.
A fixed RNG seed can be supplied for reproducibility.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import List, Dict, Optional
import re
import sys  # for exiting on missing images
import yaml
import copy  # for deep copying when duplicating samples

# Regex to detect ≥2 consecutive <think>...</think> blocks, including any whitespace between
_THINK_BLOCK_RE = re.compile(r"(?:<think>.*?</think>\s*){2,}", re.S)


def _clean_thinks(text: str, *, mode: str = "merge") -> str:
    """Process consecutive <think> blocks so that only one remains.

    Parameters
    ----------
    text : str
        The raw assistant message.
    mode : {"merge", "keep_last_only", "keep_first_only"}
        Strategy for resolving multiple consecutive think blocks.
    """

    def _merge(match: re.Match) -> str:
        joined = " ".join(
            part.strip() for part in re.findall(r"<think>(.*?)</think>", match.group(0), re.S)
        )
        return f"<think> {joined} </think>\n"

    def _keep_last(match: re.Match) -> str:
        parts = re.findall(r"<think>(.*?)</think>", match.group(0), re.S)
        last = parts[-1].strip() if parts else ""
        return f"<think> {last} </think>\n"

    def _keep_first(match: re.Match) -> str:
        parts = re.findall(r"<think>(.*?)</think>", match.group(0), re.S)
        first = parts[0].strip() if parts else ""
        return f"<think> {first} </think>\n"

    if mode == "merge":
        repl = _merge
    elif mode == "keep_last_only":
        repl = _keep_last
    elif mode == "keep_first_only":
        repl = _keep_first
    else:
        raise ValueError(f"Unknown redundant_think_mode: {mode}")

    return _THINK_BLOCK_RE.sub(repl, text)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_dataset(path: Path) -> List[Dict]:
    """Load the JSON dataset from *path* and return it as a list."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Expected top-level list in {path}, got {type(data).__name__}")
    return data


def split_buckets(data: List[Dict]):
    """Split *data* into category buckets.

    Returns a tuple (yes_list, no_list, point_list, bbox_list).
    """
    yes_list, no_list, point_list, bbox_list = [], [], [], []

    for item in data:
        q_type = item.get("question_type")
        if q_type == "yesno" or q_type == "spatial" or q_type == "depth":
            gt = str(item.get("ground_truth", "")).strip().lower()
            if gt.startswith("y") or "a" in gt:
                yes_list.append(item)
            else:
                no_list.append(item)
        elif q_type == "point":
            point_list.append(item)
        elif q_type == "bounding_box":
            bbox_list.append(item)
        else:
            # Ignore any unexpected question types
            continue
    return yes_list, no_list, point_list, bbox_list


def derive_output_path(inp: Path, balance: str, system_prompt: str, tool_config: Path) -> Path:
    """Return output path based on naming scheme, optionally placing it in a custom folder."""
    # NOTE: output folder handling is performed by the caller via the *output_folder* arg.
    if tool_config is not None:
        tool_config_name = "fulltools"
    else:
        tool_config_name = ""
    if balance == "none":
        balance_name = "unbalanced"
    else:
        balance_name = "balance"
    if system_prompt == "default":
        system_prompt_name = "default"
    else:
        system_prompt_name = ""
    filename = inp.stem + f"_{balance_name}_{system_prompt_name}_{tool_config_name}" + inp.suffix
    return Path(filename)  # Caller will join with desired directory

def _contains_identical(item: Dict) -> bool:
    """Return True if any string field in *item* (recursively) contains the word 'identical' (case-insensitive)."""
    keyword = "counterintuitive"
    def _search(value):
        if isinstance(value, str):
            return keyword in value.lower()
        if isinstance(value, list):
            return any(_search(v) for v in value)
        if isinstance(value, dict):
            return any(_search(v) for v in value.values())
        return False
    return _search(item)

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DEFAULT_SYSTEM_CONTENT_GENERAL = (
    "You are an expert in 3D spatial reasoning for robotics. "
    "Given an image and a spatial reasoning question, follow this process:\n\n"
    "1. First, think about the reasoning process as an internal monologue the first time you receive the question, and every time you receive new information.\n"
    "Your reasoning process MUST be enclosed within <think> </think> tags.\n"
    "2. After thinking, if you need additional information to answer the question, such as specific object location in the image, call the appropriate vision tool exactly once.\n"
    "3. When you receive a tool response that contains reasonable information, use that information to continue your analysis on the question.\n"
    "4. Once no further visual analysis or tool calls are needed, you MUST provide your final answer inside "
    "<answer> and </answer> tags without detailed illustrations.\n\n"
    "Example answer format: <answer> <Your final answer here> </answer>."
)


def main():
    parser = argparse.ArgumentParser(description="Create balanced subset of dataset or optionally keep full dataset.")
    parser.add_argument("input_json", type=Path, help="Path to input JSON file")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default 42)")
    parser.add_argument("--think-mode", choices=["merge", "keep_last_only", "keep_first_only"], default="keep_last_only", help="How to resolve redundant <think> blocks (default: keep_last_only)")
    parser.add_argument("--system-prompt", type=str, default=None, help="If provided, replace each sample's 'system' field with this prompt. Use the literal string 'default' to apply the built-in DEFAULT_SYSTEM_CONTENT_GENERAL.")
    parser.add_argument("--balance", choices=["min", "none"], default="min", help="Balancing strategy. 'min' (default) samples min bucket size from each category; 'none' keeps all items without balancing.")
    parser.add_argument("--image-root", type=Path, default=None, help="If provided, prepend this root directory to each image path, store absolute paths, and verify their existence.")
    parser.add_argument("--tool-config", type=Path, default=None, help="YAML file containing tool schema(s) to inject into each sample's 'tools' field.")
    parser.add_argument("--output-folder", type=Path, default=None, help="If provided, save the output JSON into this folder (will be created if it does not exist).")
    parser.add_argument("--max-sample", type=int, default=None, help="If set, randomly sample up to this many entries from the processed data before saving.")
    parser.add_argument("--prioritize-identical", action="store_true", help="When used with --balance none and --max-sample, always retain all samples that contain the word 'identical' before random subsampling.")
    parser.add_argument("--duplicate-identical", type=int, default=1, help="If >1, duplicate each sample that matches the 'identical' keyword this many times (oversampling rare cases).")
    args = parser.parse_args()

    random.seed(args.seed)
    input_path: Path = args.input_json
    # Determine output path (respecting custom output folder if given)
    output_filename = derive_output_path(input_path, args.balance, args.system_prompt, args.tool_config)
    if args.output_folder is not None:
        output_folder: Path = args.output_folder.expanduser().resolve()
        output_folder.mkdir(parents=True, exist_ok=True)
        output_path: Path = output_folder / output_filename.name
    else:
        output_path: Path = input_path.with_name(output_filename.name)
    system_prompt = None if args.system_prompt is None else (
        DEFAULT_SYSTEM_CONTENT_GENERAL if args.system_prompt.strip().lower() == "default" else args.system_prompt
    )

    # Load tool schema once if provided
    tool_schema_text = None
    if args.tool_config is not None:
        if not args.tool_config.is_file():
            raise FileNotFoundError(f"Tool config YAML not found: {args.tool_config}")

        def load_tool_schema_as_system_text(path: Path) -> str:
            """Load a YAML tool schema and format it as a system-prompt suffix.

            The format matches the Qwen custom_chat_template used during RL
            inference so that SFT and RL see identical tool formatting.
            """
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)

            if isinstance(data, dict) and "tools" in data:
                schemas = [item["tool_schema"] for item in data["tools"] if "tool_schema" in item]
            else:
                schemas = data if isinstance(data, list) else [data]

            lines = [
                "\n\n# Tools\n",
                "You may call one or more functions to assist with the user query.\n",
                "You are provided with function signatures within <tools></tools> XML tags:",
                "<tools>",
            ]
            for schema in schemas:
                lines.append(json.dumps(schema, ensure_ascii=False))
            lines.append("</tools>\n")
            lines.append(
                "For each function call, return a json object with function name and "
                "arguments within <tool_call></tool_call> XML tags:\n"
                '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
            )
            return "\n".join(lines)

        tool_schema_text = load_tool_schema_as_system_text(args.tool_config)

    data = load_dataset(input_path)
    yes_list, no_list, point_list, bbox_list = split_buckets(data)

    if args.balance == "min":
        # sample based on minimum non-empty bucket
        non_empty_buckets = [bucket for bucket in (yes_list, no_list, point_list, bbox_list) if bucket]
        if not non_empty_buckets:
            raise ValueError("No non-empty buckets found")
        N = min(len(bucket) for bucket in non_empty_buckets)
        print(f"Balancing strategy: min; sampling N={N} from each non-empty bucket → total {len(non_empty_buckets) * N} entries")
        for bucket in non_empty_buckets:
            random.shuffle(bucket)
        processed = []
        for bucket in non_empty_buckets:
            processed.extend(bucket[:N])
        random.shuffle(processed)
    else:  # 'none'
        print("Balancing strategy: none; keeping all items (think cleaning and system prompt replacement will still be applied)")
        processed = data  # keep original order

    # Oversample "identical" samples if requested
    if args.duplicate_identical > 1:
        extra_samples = []
        for item in processed:
            if _contains_identical(item):
                # create (duplicate_identical - 1) deep copies to avoid mutating original
                extra_samples.extend(copy.deepcopy(item) for _ in range(args.duplicate_identical - 1))
        if extra_samples:
            print(f"Duplicating {len(extra_samples)} 'identical' samples (factor={args.duplicate_identical})")
            processed.extend(extra_samples)

    # If prioritize_identical is requested with balance none, retain those first
    if args.balance == "none" and args.prioritize_identical and args.max_sample is not None and args.max_sample > 0:
        ident_list = [item for item in processed if _contains_identical(item)]
        non_ident_list = [item for item in processed if item not in ident_list]
        # ensure all ident_list kept, fill rest up to max_sample
        if len(ident_list) >= args.max_sample:
            processed = random.sample(ident_list, args.max_sample)
        else:
            remaining = args.max_sample - len(ident_list)
            random.shuffle(non_ident_list)
            processed = ident_list + non_ident_list[:remaining]

    # Optionally subsample the processed dataset before further processing
    if args.max_sample is not None and args.max_sample > 0:
        original_len = len(processed)
        if args.max_sample < original_len:
            random.shuffle(processed)
            processed = processed[: args.max_sample]
            print(f"Subsampling: keeping {len(processed)} out of {original_len} entries")

    # Clean redundant think blocks in assistant messages
    for item in processed:
        if system_prompt is not None:
            item["system"] = system_prompt
        for conv in item.get("conversations", []):
            if conv.get("role") == "assistant":
                if "content" in conv:
                    conv["content"] = _clean_thinks(conv["content"], mode=args.think_mode)
                if "value" in conv:
                    conv["value"] = _clean_thinks(conv["value"], mode=args.think_mode)

        # Embed tool schemas directly into the system prompt and drop the
        # separate 'tools' field so LLaMA-Factory does not double-format.
        if tool_schema_text is not None:
            item["system"] = item.get("system", "") + tool_schema_text
            item.pop("tools", None)

    # If image_root is provided, update image paths and validate existence
    if args.image_root is not None:
        image_root: Path = args.image_root.expanduser().resolve()
        for item in processed:
            images = item.get("images")
            if images is None:
                continue
            new_images = []
            for img_rel in images:
                abs_path = (image_root / img_rel).expanduser().resolve()
                if not abs_path.is_file():
                    print(f"Error: image file not found: {abs_path}", file=sys.stderr)
                    sys.exit(1)
                new_images.append(str(abs_path))
            item["images"] = new_images

    # Final shuffle when balanced; when none we keep original order
    if args.balance == "min":
        random.shuffle(processed)

    # Ensure the parent directory exists (already handled above for custom folder)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(processed, indent=2))
    print("Written", output_path)


if __name__ == "__main__":
    main()
