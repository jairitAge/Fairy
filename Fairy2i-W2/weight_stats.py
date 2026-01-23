"""
List all parameter shapes for a HF causal LM checkpoint and save to CSV.

Usage:
  python weight_stats.py \
    --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
    --output weights_stats.csv
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True, help="Path or repo id of the model.")
    ap.add_argument("--output", default="weights_stats.csv", help="CSV output path.")
    ap.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["float32", "float16", "bfloat16"],
        help="Load dtype (for memory footprint only).",
    )
    ap.add_argument("--device_map", default="cpu", help='Device map for loading, e.g., "cpu", "auto".')
    args = ap.parse_args()

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    print(f"Loading model from {args.model_path} (device_map={args.device_map}, dtype={dtype}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    rows = []
    total_params = 0
    for name, param in model.named_parameters():
        numel = param.numel()
        total_params += numel
        rows.append(
            {
                "name": name,
                "shape": "x".join(str(s) for s in param.shape),
                "numel": numel,
                "dtype": str(param.dtype),
                "requires_grad": bool(param.requires_grad),
            }
        )

    df = pd.DataFrame(rows)
    out_path = Path(args.output)
    df.to_csv(out_path, index=False)
    print(f"Saved {out_path} (total parameters: {total_params:,})")


if __name__ == "__main__":
    main()
