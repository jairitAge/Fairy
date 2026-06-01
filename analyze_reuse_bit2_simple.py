"""
Analyze reuse on separated 2-bit code CSVs (bit1/bit0), only identical or global flip.

Input: two CSVs produced by split_bit2.py (bit1=axis, bit0=sign).
Rules:
  - identical: axis equal AND sign equal
  - global_flip: axis equal AND sign all flipped (0<->1) for the compared vectors
No per-axis mixed兼容。

Supports窗口/分块、Markdown输出、并查集复用统计（组件只基于 identical/global_flip）。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_bits(bit1_path: Path, bit0_path: Path, rows: int | None, cols: int | None):
    b1 = pd.read_csv(bit1_path, header=None, dtype=int).to_numpy()
    b0 = pd.read_csv(bit0_path, header=None, dtype=int).to_numpy()
    if rows is not None and rows != -1:
        b1 = b1[:rows]
        b0 = b0[:rows]
    if cols is not None and cols != -1:
        b1 = b1[:, :cols]
        b0 = b0[:, :cols]
    return b1.astype(np.int8), b0.astype(np.int8)


def pairwise_reuse(axis_mat: np.ndarray, sign_mat: np.ndarray, dump_components: bool = False):
    """Only identical or global flip are considered compatible."""
    stats = {}

    def compute(a_mat, s_mat, axis_name: str):
        n = a_mat.shape[0]
        ident = globflip = 0
        pairs = 0

        parent = list(range(n))
        size = [1] * n

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(x, y):
            rx, ry = find(x), find(y)
            if rx == ry:
                return
            if size[rx] < size[ry]:
                rx, ry = ry, rx
            parent[ry] = rx
            size[rx] += size[ry]

        for i in range(n):
            ai, si = a_mat[i], s_mat[i]
            for j in range(i + 1, n):
                aj, sj = a_mat[j], s_mat[j]
                pairs += 1
                if not np.array_equal(ai, aj):
                    continue
                if np.array_equal(si, sj):
                    ident += 1
                    union(i, j)
                elif np.array_equal(si, 1 - sj):
                    globflip += 1
                    union(i, j)

        reusable = 0
        reusable_extra = 0
        for k in range(n):
            if find(k) == k and size[k] > 1:
                reusable += size[k]
                reusable_extra += size[k] - 1

        stats[f"{axis_name}_pairs"] = pairs
        stats[f"{axis_name}_identical"] = ident
        stats[f"{axis_name}_global_flip"] = globflip
        stats[f"{axis_name}_reusable_nodes"] = reusable
        stats[f"{axis_name}_reusable_extra"] = reusable_extra
        stats[f"{axis_name}_total_nodes"] = n
        if dump_components:
            comps = []
            for k in range(n):
                if find(k) == k and size[k] > 1:
                    members = [idx for idx in range(n) if find(idx) == k]
                    codes = [
                        "".join(f"{int(a_mat[idx, c])}{int(s_mat[idx, c])}" for c in range(a_mat.shape[1]))
                        for idx in members
                    ]
                    comps.append({"indices": members, "codes": codes})
            stats[f"{axis_name}_components"] = comps

    compute(axis_mat, sign_mat, "row")
    compute(axis_mat.T, sign_mat.T, "col")
    return stats


def main():
    ap = argparse.ArgumentParser(description="Reuse analysis on bit1/bit0 CSVs (identical/global_flip only).")
    ap.add_argument("--bit1", required=True, help="Path to bit1 CSV (axis).")
    ap.add_argument("--bit0", required=True, help="Path to bit0 CSV (sign).")
    ap.add_argument("--rows", type=int, default=None, help="Limit to first N rows (window). Use -1 for full.")
    ap.add_argument("--cols", type=int, default=None, help="Limit to first N cols (window). Use -1 for full.")
    ap.add_argument("--block_rows", type=int, default=None, help="If set, split into non-overlapping blocks of this many rows.")
    ap.add_argument("--block_cols", type=int, default=None, help="If set, split into non-overlapping blocks of this many cols.")
    ap.add_argument("--output", default=None, help="If set, write a Markdown report to this file.")
    ap.add_argument("--dump_components", action="store_true", help="Dump reusable components (indices + codes).")
    args = ap.parse_args()

    axis_mat, sign_mat = load_bits(Path(args.bit1), Path(args.bit0), args.rows, args.cols)

    lines: list[str] = []
    def emit(text: str):
        if args.output is None:
            print(text)
        lines.append(text)

    def pct(x, total):
        return 0.0 if total == 0 else 100.0 * x / total

    def print_stats(label, stats, row_dim: int, col_dim: int):
        for axis_name in ("row", "col"):
            pairs = stats[f"{axis_name}_pairs"]
            ident = stats[f"{axis_name}_identical"]
            gflip = stats[f"{axis_name}_global_flip"]
            denom = row_dim if axis_name == "row" else col_dim
            reuse = ident + gflip
            reuse_nodes = stats[f"{axis_name}_reusable_nodes"]
            reuse_extra = stats[f"{axis_name}_reusable_extra"]
            total_nodes = stats[f"{axis_name}_total_nodes"]
            emit(f"- **{label} / {axis_name}**: pairs={pairs}, denom={denom}")
            emit(f"  - identical: {ident} ({pct(ident, denom):.2f}%)")
            emit(f"  - global_flip: {gflip} ({pct(gflip, denom):.2f}%)")
            emit(f"  - total_reuse (identical + global_flip): {reuse} ({pct(reuse, denom):.2f}%)")
            emit(f"  - component_reuse (nodes in reusable groups): {reuse_nodes}/{total_nodes} ({pct(reuse_nodes, total_nodes):.2f}%)")
            emit(f"  - component_reuse_extra (beyond 1 per component): {reuse_extra}/{total_nodes} ({pct(reuse_extra, total_nodes):.2f}%)")
            if args.dump_components:
                comps = stats.get(f"{axis_name}_components", [])
                if comps:
                    emit(f"  - components (size>1):")
                    for comp in comps:
                        emit(f"    - idx={comp['indices']} codes={comp['codes']}")

    if args.block_rows and args.block_cols:
        br, bc = args.block_rows, args.block_cols
        n_rows, n_cols = axis_mat.shape
        block_id = 0
        for r0 in range(0, n_rows - n_rows % br, br):
            for c0 in range(0, n_cols - n_cols % bc, bc):
                a_blk = axis_mat[r0:r0 + br, c0:c0 + bc]
                s_blk = sign_mat[r0:r0 + br, c0:c0 + bc]
                blk_stats = pairwise_reuse(a_blk, s_blk, dump_components=args.dump_components)
                label = f"block {block_id} (rows {r0}-{r0+br-1}, cols {c0}-{c0+bc-1})"
                print_stats(label, blk_stats, br, bc)
                block_id += 1
    else:
        stats = pairwise_reuse(axis_mat, sign_mat, dump_components=args.dump_components)
        rdim, cdim = axis_mat.shape
        print_stats("full", stats, rdim, cdim)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text("\n".join(lines))
        print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
