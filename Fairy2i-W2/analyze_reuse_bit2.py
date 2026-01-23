"""
Analyze reuse on 2-bit code CSVs (axis/sign).

Code format per element (string of two bits):
  bit1 = axis (0=real, 1=imag)
  bit0 = sign (0=positive/zero, 1=negative)

Equivalence rules between two rows/cols:
  - identical: axis equal AND sign equal
  - global sign flip: axis equal AND sign all flipped
  - per-axis compatible: axis equal AND for each axis (real/imag) the signs
    are either identical or all flipped within that axis (can differ between axes)
    e.g. [01,01,10,10] vs [00,00,10,10] (real flipped, imag same) are compatible.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_bit2(path: Path, rows: int | None, cols: int | None):
    df = pd.read_csv(path, header=None, dtype=str)
    arr = df.to_numpy()
    if rows is not None and rows != -1:
        arr = arr[:rows]
    if cols is not None and cols != -1:
        arr = arr[:, :cols]
    # split into axis/sign matrices
    axis = np.vectorize(lambda s: int(str(s)[0]))(arr)
    sign = np.vectorize(lambda s: int(str(s)[1]))(arr)
    return axis.astype(np.int8), sign.astype(np.int8)


def _per_axis_compatible(axis_row, sign_a, sign_b):
    """axis must already be identical."""
    for ax in (0, 1):
        mask = axis_row == ax
        if not mask.any():
            continue
        sa, sb = sign_a[mask], sign_b[mask]
        if np.array_equal(sa, sb):
            continue
        if np.array_equal(sa, 1 - sb):
            continue
        return False
    return True


def pairwise_reuse(axis_mat: np.ndarray, sign_mat: np.ndarray, dump_components: bool = False):
    """Compute stats over rows and cols with the equivalence rules (pairwise + component reuse)."""
    stats = {}

    def compute(a_mat, s_mat, axis_name: str):
        n = a_mat.shape[0]
        ident = globflip = per_axis = 0
        pairs = 0

        # DSU for component-level reuse (any compatible edge connects)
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
                    per_axis += 1  # global flip is also per-axis compatible
                    union(i, j)
                elif _per_axis_compatible(ai, si, sj):
                    per_axis += 1
                    union(i, j)

        # component-level reusable count: nodes in components of size > 1
        reusable = 0  # nodes in components size>1
        reusable_extra = 0  # nodes that are "reused" beyond one per component
        for k in range(n):
            if find(k) == k and size[k] > 1:
                reusable += size[k]
                reusable_extra += size[k] - 1

        stats[f"{axis_name}_pairs"] = pairs
        stats[f"{axis_name}_identical"] = ident
        stats[f"{axis_name}_global_flip"] = globflip
        stats[f"{axis_name}_per_axis_compatible"] = per_axis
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
    parser = argparse.ArgumentParser(description="Detect reuse on 2-bit code CSVs (axis/sign).")
    parser.add_argument("--csv", required=True, help="Path to 2-bit code CSV (e.g., U_code_bit2.csv).")
    parser.add_argument("--rows", type=int, default=None, help="Limit to first N rows (window).")
    parser.add_argument("--cols", type=int, default=None, help="Limit to first N cols (window).")
    parser.add_argument("--block_rows", type=int, default=None, help="If set, split into non-overlapping blocks of this many rows.")
    parser.add_argument("--block_cols", type=int, default=None, help="If set, split into non-overlapping blocks of this many cols.")
    parser.add_argument("--output", default=None, help="If set, write a Markdown report to this file.")
    parser.add_argument("--dump_components", action="store_true", help="If set, dump reusable components (indices + codes).")
    args = parser.parse_args()

    axis_mat, sign_mat = load_bit2(Path(args.csv), args.rows, args.cols)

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
            pax = stats[f"{axis_name}_per_axis_compatible"]
            denom = row_dim if axis_name == "row" else col_dim
            reuse = ident + pax  # total reusable (identical + per-axis compatible; per-axis includes global_flip)
            reuse_nodes = stats[f"{axis_name}_reusable_nodes"]
            reuse_extra = stats[f"{axis_name}_reusable_extra"]
            total_nodes = stats[f"{axis_name}_total_nodes"]
            emit(f"- **{label} / {axis_name}**: pairs={pairs}, denom={denom}")
            emit(f"  - identical: {ident} ({pct(ident, denom):.2f}%)")
            emit(f"  - global_flip: {gflip} ({pct(gflip, denom):.2f}%)")
            emit(f"  - per_axis_compatible (includes global_flip): {pax} ({pct(pax, denom):.2f}%)")
            emit(f"  - total_reuse (identical + per_axis_compatible): {reuse} ({pct(reuse, denom):.2f}%)")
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
                stats = pairwise_reuse(a_blk, s_blk, dump_components=args.dump_components)
                label = f"block {block_id} (rows {r0}-{r0+br-1}, cols {c0}-{c0+bc-1})"
                print_stats(label, stats, br, bc)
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
