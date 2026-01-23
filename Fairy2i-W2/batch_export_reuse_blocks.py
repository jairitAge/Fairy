"""
Batch export PhaseQuant V1 code (U/W) for eligible Linear layers and run 1-bit reuse
analysis on four row windows (start / ~1/3 / ~2/3 / end), each window size 8 x 2048.

Pipeline per layer:
 1) Decompose weight (2n x 2m) -> U/W real/imag.
 2) PhaseQuant V1 code (±1/0) -> bit2 strings, plus bit1 (axis) / bit0 (sign) CSVs.
 3) On four row windows (start / ~1/3 / ~2/3 / end), each of size rows 8 and cols 2048
    (columns start at 0), run 1-bit reuse (identical or 1-bit off, no flip) for bit1/bit0.

Outputs are placed under {output_dir}/{layer_name_sanitized}/:
  - {safe}_U_code_bit2_01.csv, {safe}_W_code_bit2_01.csv
  - {safe}_U_bit1.csv, {safe}_U_bit0.csv, {safe}_W_bit1.csv, {safe}_W_bit0.csv
  - reuse_U_bit1.md / reuse_U_bit0.md / reuse_W_bit1.md / reuse_W_bit0.md

Usage (example):
  python batch_export_reuse_blocks.py \
    --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
    --output_dir dumps_reuse_blocks \
    --device_map cpu \
    --dtype bfloat16 \
    --max_layers 50
"""

import argparse
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from analyze_reuse_1bit import pairwise_reuse


def sanitize(name: str) -> str:
    return name.replace(".", "_").replace("/", "_")


def decompose_weight(A: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n, m = A.shape[0] // 2, A.shape[1] // 2
    A11, A12 = A[:n, :m], A[:n, m:]
    A21, A22 = A[n:, :m], A[n:, m:]
    U_re = 0.5 * (A11 + A22)
    U_im = 0.5 * (A21 - A12)
    W_re = 0.5 * (A11 - A22)
    W_im = 0.5 * (A12 + A21)
    return U_re, U_im, W_re, W_im


def phasequant_v1_code(real: torch.Tensor, imag: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    phase = torch.angle(real + 1j * imag)
    real_pos = (phase >= -math.pi / 4) & (phase < math.pi / 4)
    real_neg = (phase >= 3 * math.pi / 4) | (phase < -3 * math.pi / 4)
    imag_pos = (phase >= math.pi / 4) & (phase < 3 * math.pi / 4)
    imag_neg = (phase >= -3 * math.pi / 4) & (phase < -math.pi / 4)

    code_re = torch.zeros_like(real)
    code_im = torch.zeros_like(imag)
    code_re[real_pos] = 1.0
    code_re[real_neg] = -1.0
    code_im[imag_pos] = 1.0
    code_im[imag_neg] = -1.0
    return code_re, code_im


def save_bit2(code_re: torch.Tensor, code_im: torch.Tensor, path: Path):
    cr = code_re.cpu().numpy()
    ci = code_im.cpu().numpy()

    def encode(r, i):
        if r != 0 and i == 0:
            axis, sign = 0, (0 if r > 0 else 1)  # real
        elif i != 0 and r == 0:
            axis, sign = 1, (0 if i > 0 else 1)  # imag
        elif r == 0 and i == 0:
            axis, sign = 0, 0
        else:
            axis, sign = 0, (0 if r > 0 else 1)
        return f"{axis}{sign}"

    table = [[encode(r, i) for r, i in zip(row_r, row_i)] for row_r, row_i in zip(cr, ci)]
    pd.DataFrame(table).to_csv(path, header=False, index=False)
    print(f"Saved {path}")


def split_bit2(bit2_path: Path, out_prefix: Path):
    df = pd.read_csv(bit2_path, header=None, dtype=str)
    bit1 = df.applymap(lambda s: int(str(s)[0]))
    bit0 = df.applymap(lambda s: int(str(s)[1]))
    out1 = Path(f"{out_prefix}_bit1.csv")
    out0 = Path(f"{out_prefix}_bit0.csv")
    bit1.to_csv(out1, header=False, index=False)
    bit0.to_csv(out0, header=False, index=False)
    print(f"Saved {out1}")
    print(f"Saved {out0}")
    return out1, out0


def compute_row_starts(total_rows: int, block_rows: int) -> List[int]:
    starts = [
        0,
        max(0, total_rows - block_rows),
        max(0, int(total_rows / 3) - block_rows // 2),
        max(0, int(2 * total_rows / 3) - block_rows // 2),
    ]
    starts = [min(s, max(0, total_rows - block_rows)) for s in starts]
    seen = set()
    uniq = []
    for s in starts:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def analyze_one_bit(
    csv_path: Path,
    row_start: int,
    row_len: int,
    col_start: int,
    col_len: int,
) -> Tuple[str, dict]:
    df = pd.read_csv(csv_path, header=None, dtype=int)
    arr = df.to_numpy().astype(np.int8)
    r0, r1 = row_start, min(arr.shape[0], row_start + row_len)
    c0, c1 = col_start, min(arr.shape[1], col_start + col_len)
    blk = arr[r0:r1, c0:c1]
    stats = pairwise_reuse(
        blk,
        dump_components=True,
        include_flip=False,
        allow_oneoff=True,   # allow 1-bit difference
        base_oneoff=True,    # greedy base grouping with Hamming<=1
    )
    label = f"rows {r0}-{r1-1}, cols {c0}-{c1-1}"
    return label, stats


def emit_stats(label: str, stats: dict, row_dim: int, col_dim: int) -> List[str]:
    lines: List[str] = []

    def pct(x, total):
        return 0.0 if total == 0 else 100.0 * x / total

    for axis_name in ("row", "col"):
        pairs = stats[f"{axis_name}_pairs"]
        ident = stats[f"{axis_name}_identical"]
        flip = stats[f"{axis_name}_flipped"]
        denom = row_dim if axis_name == "row" else col_dim
        reuse = ident  # flip not counted
        reuse_nodes = stats[f"{axis_name}_reusable_nodes"]
        reuse_extra = stats[f"{axis_name}_reusable_extra"]
        total_nodes = stats[f"{axis_name}_total_nodes"]
        lines.append(f"- **{label} / {axis_name}**: pairs={pairs}, denom={denom}")
        lines.append(f"  - identical: {ident} ({pct(ident, denom):.2f}%)")
        lines.append(f"  - flipped: {flip} ({pct(flip, denom):.2f}%)")
        lines.append(f"  - total_reuse (identical only): {reuse} ({pct(reuse, denom):.2f}%)")
        lines.append(f"  - component_reuse (nodes in reusable groups): {reuse_nodes}/{total_nodes} ({pct(reuse_nodes, total_nodes):.2f}%)")
        lines.append(f"  - component_reuse_extra (beyond 1 per component): {reuse_extra}/{total_nodes} ({pct(reuse_extra, total_nodes):.2f}%)")
        comps = stats.get(f"{axis_name}_components", [])
        lines.append(f"  - components (size>1):")
        if comps:
            for comp in comps:
                base_str = f"base={comp.get('base', 'n/a')} " if "base" in comp else ""
                lines.append(f"    - {base_str}size={len(comp['indices'])} idx={comp['indices']} codes={comp['codes']}")
            sorted_comps = sorted(comps, key=lambda c: len(c["indices"]), reverse=True)
            lines.append(f"  - components_sorted_by_size:")
            for comp in sorted_comps:
                base_str = f"base={comp.get('base', 'n/a')} " if "base" in comp else ""
                lines.append(f"    - {base_str}size={len(comp['indices'])} idx={comp['indices']}")
        else:
            lines.append("    - None")
    return lines


def main():
    ap = argparse.ArgumentParser(description="Batch export U/W bit2 and run 1-bit reuse on 4 windows per layer.")
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--output_dir", default="dumps_reuse_blocks")
    ap.add_argument("--device_map", default="cpu")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--max_layers", type=int, default=50)
    ap.add_argument("--block_rows", type=int, default=8)
    ap.add_argument("--block_cols", type=int, default=2048)
    args = ap.parse_args()

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path} (device_map={args.device_map}, dtype={dtype}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )

    eligible = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if module.in_features % 2 == 0 and module.out_features % 2 == 0:
                eligible.append((name, module))
    eligible = eligible[: args.max_layers]
    print(f"Found {len(eligible)} eligible Linear layers, processing...")

    for name, module in eligible:
        safe = sanitize(name)
        layer_dir = out_root / safe
        layer_dir.mkdir(parents=True, exist_ok=True)
        print(f"Processing {name}")
        with torch.no_grad():
            A = module.weight.detach().float().cpu()
            U_re, U_im, W_re, W_im = decompose_weight(A)
            U_code_re, U_code_im = phasequant_v1_code(U_re, U_im)
            W_code_re, W_code_im = phasequant_v1_code(W_re, W_im)

            # save bit2
            U_bit2_path = layer_dir / f"{safe}_U_code_bit2_01.csv"
            W_bit2_path = layer_dir / f"{safe}_W_code_bit2_01.csv"
            save_bit2(U_code_re, U_code_im, U_bit2_path)
            save_bit2(W_code_re, W_code_im, W_bit2_path)

            # split to bit1/bit0
            U_bit1_path, U_bit0_path = split_bit2(U_bit2_path, layer_dir / f"{safe}_U_code_split")
            W_bit1_path, W_bit0_path = split_bit2(W_bit2_path, layer_dir / f"{safe}_W_code_split")

            # analyze four column windows for each 1-bit file
            bit_paths = [
                ("U_bit1", U_bit1_path),
                ("U_bit0", U_bit0_path),
                ("W_bit1", W_bit1_path),
                ("W_bit0", W_bit0_path),
            ]
            total_cols = U_code_re.shape[1]
            total_rows = U_code_re.shape[0]
            col_start = 0  # always from first column
            col_len = min(args.block_cols, total_cols)
            row_starts = compute_row_starts(total_rows, args.block_rows)
            row_len = min(args.block_rows, total_rows)
            for tag, path in bit_paths:
                lines: List[str] = []
                lines.append(f"# {tag}: row_starts={row_starts}, block_rows={row_len}, col_start={col_start}, block_cols={col_len}")
                for idx, r0 in enumerate(row_starts):
                    label, stats = analyze_one_bit(
                        path, row_start=r0, row_len=row_len, col_start=col_start, col_len=col_len
                    )
                    lines.extend(emit_stats(f"block {idx} ({label})", stats, row_len, col_len))
                md_path = layer_dir / f"reuse_{tag}.md"
                md_path.write_text("\n".join(lines))
                print(f"Saved {md_path}")

    print("All done.")


if __name__ == "__main__":
    main()
