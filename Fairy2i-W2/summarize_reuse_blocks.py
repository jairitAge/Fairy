"""
Summarize reuse reports produced by batch_export_reuse_blocks.py.

For each layer dir under --root, and for each report file:
  reuse_U_bit1.md, reuse_U_bit0.md, reuse_W_bit1.md, reuse_W_bit0.md
extract each block with denom=2048 on the "col" axis, pick the top-16
components by size, sum their sizes, and record their bases.

Outputs a Markdown table.

Usage:
  python summarize_reuse_blocks.py --root dumps_reuse_blocks --output reuse_summary.md
"""

import argparse
import re
from pathlib import Path


REPORT_NAMES = ["reuse_U_bit1.md", "reuse_U_bit0.md", "reuse_W_bit1.md", "reuse_W_bit0.md"]


def parse_report(path: Path):
    """
    Return list of entries: {block_label, axis, denom, components: [(size, base)]}
    """
    lines = path.read_text().splitlines()
    entries = []
    current = None
    in_sorted_section = False
    for line in lines:
        header = re.match(r"- \*\*(block .*?) / (\w+)\*\*: .*denom=(\d+)", line)
        if header:
            if current:
                entries.append(current)
            block_label = header.group(1)
            axis = header.group(2)
            denom = int(header.group(3))
            current = {"block": block_label, "axis": axis, "denom": denom, "comps": []}
            in_sorted_section = False
            continue
        if current is None:
            continue
        if "components_sorted_by_size" in line:
            in_sorted_section = True
            continue
        if in_sorted_section:
            # skip duplicate listing in sorted section
            continue
        comp_match = re.match(r"\s*- base=([0-9n/a]+)\s*size=(\d+)", line)
        if comp_match:
            base = comp_match.group(1)
            size = int(comp_match.group(2))
            current["comps"].append((size, base))
    if current:
        entries.append(current)
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Root output dir (e.g., dumps_reuse_blocks)")
    ap.add_argument("--output", default="reuse_summary.md", help="Markdown output path")
    ap.add_argument("--topk", type=int, default=16, help="Top-K components to sum")
    ap.add_argument("--denom", type=int, default=2048, help="Only consider blocks with this denom on col axis")
    args = ap.parse_args()

    root = Path(args.root)
    layers = sorted([p for p in root.iterdir() if p.is_dir()])
    lines = []
    lines.append(f"# Reuse summary (col denom={args.denom}, top{args.topk} components)")
    lines.append("")
    lines.append("| layer | report | block | top_sum | top_pairs (base:size) |")
    lines.append("| --- | --- | --- | --- | --- |")

    for layer_dir in layers:
        for rep_name in REPORT_NAMES:
            rep_path = layer_dir / rep_name
            if not rep_path.exists():
                continue
            entries = parse_report(rep_path)
            for entry in entries:
                if entry["axis"] != "col" or entry["denom"] != args.denom:
                    continue
                comps = sorted(entry["comps"], key=lambda x: x[0], reverse=True)
                top = comps[: args.topk]
                top_sum = sum(size for size, _ in top)
                top_pairs = [f"{base}:{size}" for size, base in top]
                lines.append(
                    f"| {layer_dir.name} | {rep_name} | {entry['block']} | {top_sum} | {top_pairs} |"
                )

    out_path = Path(args.output)
    out_path.write_text("\n".join(lines))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
