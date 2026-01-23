"""
Analyze reuse on 1-bit code CSV (values in {0,1}), e.g., bit1 or bit0 alone.

Checks row/col pairs that are:
  - identical (exactly equal)
  - flipped (all bits inverted 0<->1)

Supports窗口/分块、Markdown输出、并查集统计（组件基于 identical 或 flipped）。
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def load_matrix(path: Path, rows: int | None, cols: int | None) -> np.ndarray:
    df = pd.read_csv(path, header=None, dtype=int)
    arr = df.to_numpy()
    if rows is not None and rows != -1:
        arr = arr[:rows]
    if cols is not None and cols != -1:
        arr = arr[:, :cols]
    return arr.astype(np.int8)


def hamming_dist(a: np.ndarray, b: np.ndarray) -> int:
    return int(np.count_nonzero(a != b))


def pairwise_reuse(
    mat: np.ndarray,
    dump_components: bool = False,
    include_flip: bool = True,
    allow_oneoff: bool = False,
    base_oneoff: bool = False,
):
    stats = {}

    def compute(vecs, axis_name: str):
        n = vecs.shape[0]
        comps = []
        if base_oneoff:
            # Greedy grouping: pick a base, group all vectors within Hamming<=1 of base (or flipped base if allowed)
            assigned = [False] * n
            ident = flipped = 0
            total_pairs = 0
            for i in range(n):
                if assigned[i]:
                    continue
                base = vecs[i]
                flipped_base = 1 - base
                group_idx = [i]
                assigned[i] = True
                for j in range(i + 1, n):
                    if assigned[j]:
                        continue
                    vj = vecs[j]
                    if hamming_dist(base, vj) <= (1 if allow_oneoff else 0):
                        group_idx.append(j)
                        assigned[j] = True
                    elif include_flip and hamming_dist(flipped_base, vj) <= (1 if allow_oneoff else 0):
                        group_idx.append(j)
                        assigned[j] = True
                if len(group_idx) > 1:
                    codes = ["".join(str(bit) for bit in vecs[idx]) for idx in group_idx]
                    comps.append({"base": i, "indices": group_idx, "codes": codes})
                    total_pairs += len(group_idx) * (len(group_idx) - 1) // 2
                    for idx in group_idx:
                        if np.array_equal(vecs[idx], base):
                            ident += 1
                        elif include_flip and np.array_equal(vecs[idx], flipped_base):
                            flipped += 1
            reusable = sum(len(c["indices"]) for c in comps)
            reusable_extra = sum(len(c["indices"]) - 1 for c in comps)
            stats[f"{axis_name}_pairs"] = total_pairs
            stats[f"{axis_name}_identical"] = ident
            stats[f"{axis_name}_flipped"] = flipped
            stats[f"{axis_name}_reusable_nodes"] = reusable
            stats[f"{axis_name}_reusable_extra"] = reusable_extra
            stats[f"{axis_name}_total_nodes"] = n
            if dump_components:
                stats[f"{axis_name}_components"] = comps
            return

        ident = flipped = 0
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
            vi = vecs[i]
            for j in range(i + 1, n):
                vj = vecs[j]
                pairs += 1
                equal = np.array_equal(vi, vj)
                if not equal and allow_oneoff:
                    equal = (np.count_nonzero(vi != vj) <= 1)

                flip_match = np.array_equal(vi, 1 - vj)
                if not flip_match and allow_oneoff:
                    flip_match = (np.count_nonzero(vi != (1 - vj)) <= 1)

                if equal:
                    ident += 1
                    union(i, j)
                elif flip_match:
                    flipped += 1
                    if include_flip:
                        union(i, j)

        reusable = 0
        reusable_extra = 0
        for k in range(n):
            if find(k) == k and size[k] > 1:
                reusable += size[k]
                reusable_extra += size[k] - 1

        stats[f"{axis_name}_pairs"] = pairs
        stats[f"{axis_name}_identical"] = ident
        stats[f"{axis_name}_flipped"] = flipped
        stats[f"{axis_name}_reusable_nodes"] = reusable
        stats[f"{axis_name}_reusable_extra"] = reusable_extra
        stats[f"{axis_name}_total_nodes"] = n
        if dump_components:
            comps = []
            for k in range(n):
                if find(k) == k and size[k] > 1:
                    members = [idx for idx in range(n) if find(idx) == k]
                    codes = ["".join(str(bit) for bit in vecs[idx]) for idx in members]
                    comps.append({"indices": members, "codes": codes})
            stats[f"{axis_name}_components"] = comps

    compute(mat, "row")
    compute(mat.T, "col")
    return stats


def main():
    ap = argparse.ArgumentParser(description="Reuse analysis on 1-bit code CSV (identical/flipped only).")
    ap.add_argument("--csv", required=True, help="Path to 1-bit CSV (values 0/1).")
    ap.add_argument("--rows", type=int, default=None, help="Limit to first N rows (window). Use -1 for full.")
    ap.add_argument("--cols", type=int, default=None, help="Limit to first N cols (window). Use -1 for full.")
    ap.add_argument("--block_rows", type=int, default=None, help="If set, split into non-overlapping blocks of this many rows.")
    ap.add_argument("--block_cols", type=int, default=None, help="If set, split into non-overlapping blocks of this many cols.")
    ap.add_argument("--output", default=None, help="If set, write a Markdown report to this file.")
    ap.add_argument("--dump_components", action="store_true", help="Dump reusable components (indices + codes).")
    ap.add_argument("--include_flip", action="store_true", help="If set, treat flipped vectors as reusable; otherwise only identical.")
    ap.add_argument("--allow_oneoff", action="store_true", help="If set, allow Hamming distance<=1 to count as match (identical or flipped).")
    ap.add_argument(
        "--base_oneoff",
        action="store_true",
        help="Greedy grouping with a base vector; members must be within 1 bit of the base (or its flip if allowed).",
    )
    args = ap.parse_args()

    mat = load_matrix(Path(args.csv), args.rows, args.cols)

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
            flip = stats[f"{axis_name}_flipped"]
            denom = row_dim if axis_name == "row" else col_dim
            reuse = ident + (flip if args.include_flip else 0)
            reuse_nodes = stats[f"{axis_name}_reusable_nodes"]
            reuse_extra = stats[f"{axis_name}_reusable_extra"]
            total_nodes = stats[f"{axis_name}_total_nodes"]
            emit(f"- **{label} / {axis_name}**: pairs={pairs}, denom={denom}")
            emit(f"  - identical: {ident} ({pct(ident, denom):.2f}%)")
            emit(f"  - flipped: {flip} ({pct(flip, denom):.2f}%)")
            emit(f"  - total_reuse (identical + flipped*{int(args.include_flip)}): {reuse} ({pct(reuse, denom):.2f}%)")
            emit(f"  - component_reuse (nodes in reusable groups): {reuse_nodes}/{total_nodes} ({pct(reuse_nodes, total_nodes):.2f}%)")
            emit(f"  - component_reuse_extra (beyond 1 per component): {reuse_extra}/{total_nodes} ({pct(reuse_extra, total_nodes):.2f}%)")
            if args.dump_components:
                comps = stats.get(f"{axis_name}_components", [])
                emit(f"  - components (size>1):")
                if comps:
                    for comp in comps:
                        base_str = f"base={comp['base']} " if 'base' in comp else ""
                        emit(f"    - {base_str}size={len(comp['indices'])} idx={comp['indices']} codes={comp['codes']}")
                    # Sorted summary by size desc
                    sorted_comps = sorted(comps, key=lambda c: len(c["indices"]), reverse=True)
                    emit(f"  - components_sorted_by_size:")
                    for comp in sorted_comps:
                        base_str = f"base={comp['base']} " if 'base' in comp else ""
                        emit(f"    - {base_str}size={len(comp['indices'])} idx={comp['indices']}")
                else:
                    emit("    - None")

    if args.block_rows and args.block_cols:
        br, bc = args.block_rows, args.block_cols
        n_rows, n_cols = mat.shape
        block_id = 0
        for r0 in range(0, n_rows - n_rows % br, br):
            for c0 in range(0, n_cols - n_cols % bc, bc):
                blk = mat[r0:r0 + br, c0:c0 + bc]
                blk_stats = pairwise_reuse(
                    blk,
                    dump_components=args.dump_components,
                    include_flip=args.include_flip,
                    allow_oneoff=(args.allow_oneoff or args.base_oneoff),
                    base_oneoff=args.base_oneoff,
                )
                label = f"block {block_id} (rows {r0}-{r0+br-1}, cols {c0}-{c0+bc-1})"
                print_stats(label, blk_stats, br, bc)
                block_id += 1
    else:
        stats = pairwise_reuse(
            mat,
            dump_components=args.dump_components,
            include_flip=args.include_flip,
            allow_oneoff=(args.allow_oneoff or args.base_oneoff),
            base_oneoff=args.base_oneoff,
        )
        rdim, cdim = mat.shape
        print_stats("full", stats, rdim, cdim)

    if args.output:
        out_path = Path(args.output)
        out_path.write_text("\n".join(lines))
        print(f"Saved report to {out_path}")


if __name__ == "__main__":
    main()
