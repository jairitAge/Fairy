"""
Batch export PhaseQuant V1 code/bit2 for multiple Linear layers and run reuse analysis.

Usage:
  python batch_export_analyze.py --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 --output_dir dumps_batch --max_layers 50 --device cpu
"""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

from model_module.quantization import PhaseQuantSTE
from analyze_reuse_bit2 import load_bit2, pairwise_reuse


def sanitize_name(name: str) -> str:
    return name.replace(".", "_").replace("/", "_")


def decompose_weight(A: torch.Tensor):
    n, m = A.shape[0] // 2, A.shape[1] // 2
    A11, A12 = A[:n, :m], A[:n, m:]
    A21, A22 = A[n:, :m], A[n:, m:]
    U_re = 0.5 * (A11 + A22)
    U_im = 0.5 * (A21 - A12)
    W_re = 0.5 * (A11 - A22)
    W_im = 0.5 * (A12 + A21)
    return U_re, U_im, W_re, W_im


def phasequant_v1_code(real: torch.Tensor, imag: torch.Tensor):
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


def run_report(csv_path: Path, rows: int, cols: int, br: int, bc: int, out_md: Path, dump_components: bool):
    axis_mat, sign_mat = load_bit2(csv_path, rows, cols)
    stats = pairwise_reuse(axis_mat, sign_mat, dump_components=dump_components)

    lines: list[str] = []

    def pct(x, total):
        return 0.0 if total == 0 else 100.0 * x / total

    def emit(text: str):
        lines.append(text)

    def print_stats(label, stats_dict, row_dim: int, col_dim: int):
        for axis_name in ("row", "col"):
            pairs = stats_dict[f"{axis_name}_pairs"]
            ident = stats_dict[f"{axis_name}_identical"]
            gflip = stats_dict[f"{axis_name}_global_flip"]
            pax = stats_dict[f"{axis_name}_per_axis_compatible"]
            denom = row_dim if axis_name == "row" else col_dim
            reuse = ident + pax
            reuse_nodes = stats_dict[f"{axis_name}_reusable_nodes"]
            reuse_extra = stats_dict[f"{axis_name}_reusable_extra"]
            total_nodes = stats_dict[f"{axis_name}_total_nodes"]
            emit(f"- **{label} / {axis_name}**: pairs={pairs}, denom={denom}")
            emit(f"  - identical: {ident} ({pct(ident, denom):.2f}%)")
            emit(f"  - global_flip: {gflip} ({pct(gflip, denom):.2f}%)")
            emit(f"  - per_axis_compatible (includes global_flip): {pax} ({pct(pax, denom):.2f}%)")
            emit(f"  - total_reuse (identical + per_axis_compatible): {reuse} ({pct(reuse, denom):.2f}%)")
            emit(f"  - component_reuse (nodes in reusable groups): {reuse_nodes}/{total_nodes} ({pct(reuse_nodes, total_nodes):.2f}%)")
            emit(f"  - component_reuse_extra (beyond 1 per component): {reuse_extra}/{total_nodes} ({pct(reuse_extra, total_nodes):.2f}%)")
            if dump_components:
                comps = stats_dict.get(f"{axis_name}_components", [])
                if comps:
                    emit(f"  - components (size>1):")
                    for comp in comps:
                        emit(f"    - idx={comp['indices']} codes={comp['codes']}")

    if br is not None and bc is not None:
        n_rows, n_cols = axis_mat.shape
        block_id = 0
        for r0 in range(0, n_rows - n_rows % br, br):
            for c0 in range(0, n_cols - n_cols % bc, bc):
                a_blk = axis_mat[r0:r0 + br, c0:c0 + bc]
                s_blk = sign_mat[r0:r0 + br, c0:c0 + bc]
                blk_stats = pairwise_reuse(a_blk, s_blk, dump_components=dump_components)
                label = f"block {block_id} (rows {r0}-{r0+br-1}, cols {c0}-{c0+bc-1})"
                print_stats(label, blk_stats, br, bc)
                block_id += 1
    else:
        print_stats("full", stats, axis_mat.shape[0], axis_mat.shape[1])

    out_md.write_text("\n".join(lines))
    print(f"Saved report to {out_md}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--output_dir", default="dumps_batch")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max_layers", type=int, default=50)
    parser.add_argument("--dump_components", action="store_true")
    args = parser.parse_args()

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path} on {args.device} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float32,
        device_map=args.device,
        trust_remote_code=True,
    )

    # collect eligible Linear layers
    eligible = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            if module.in_features % 2 == 0 and module.out_features % 2 == 0:
                eligible.append((name, module))
    eligible = eligible[: args.max_layers]
    print(f"Found {len(eligible)} eligible Linear layers (even dims), processing...")

    for name, module in eligible:
        safe = sanitize_name(name)
        out_dir = out_root  # flat output; filenames carry layer suffix
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"Processing layer {name} -> {out_dir} (prefix {safe})")
        with torch.no_grad():
            A = module.weight.detach().float().cpu()
            U_re, U_im, W_re, W_im = decompose_weight(A)
            U_code_re, U_code_im = phasequant_v1_code(U_re, U_im)
            W_code_re, W_code_im = phasequant_v1_code(W_re, W_im)

            # save bit2
            save_bit2(U_code_re, U_code_im, out_dir / f"{safe}_U_code_bit2.csv")
            save_bit2(W_code_re, W_code_im, out_dir / f"{safe}_W_code_bit2.csv")

            # run two analyses
            run_report(
                out_dir / f"{safe}_U_code_bit2.csv",
                rows=128,
                cols=8,
                br=128,
                bc=8,
                out_md=out_dir / f"reuse_{safe}_r128c8.md",
                dump_components=args.dump_components,
            )
            run_report(
                out_dir / f"{safe}_U_code_bit2.csv",
                rows=8,
                cols=128,
                br=8,
                bc=128,
                out_md=out_dir / f"reuse_{safe}_r8c128.md",
                dump_components=args.dump_components,
            )

    print("All done.")


if __name__ == "__main__":
    main()
