"""
Activation outlier probe for LLaMA-like models (q_proj / gate_proj).

What it does:
- Load a HF causal LM checkpoint (e.g., Fairy2i-W2 / LLaMA-2-7b).
- Sample >=100 texts from a dataset (wikitext-2 as default; can switch to c4).
- Hook the inputs to selected Linear layers (q_proj and gate_proj at layers 0/15/31 by default).
- For each channel (hidden size), track:
    * max absolute activation across all samples
    * how often it exceeds a fixed threshold (default 20.0)
    * group-wise outlier sets and IoU across groups
- Emit a Markdown report and a CSV with per-channel stats for each probed layer.

Usage (example):
  python analyze_activation_outliers.py \
    --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
    --dataset wikitext \
    --num_samples 120 \
    --seq_len 256 \
    --layers 0 15 31 \
    --output_dir out_activation_stats
"""

import argparse
import math
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode


def find_target_modules(model: nn.Module, target_layers: List[int], kind: str) -> Dict[str, nn.Linear]:
    """Find modules whose name endswith kind (e.g., self_attn.q_proj or mlp.gate_proj) at specific layer indices."""
    hits: Dict[str, nn.Linear] = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        for idx in target_layers:
            suffix = f"model.layers.{idx}.{kind}"
            if name.endswith(suffix):
                hits[name] = module
    return hits


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dataset", default="wikitext", choices=["wikitext", "c4"])
    ap.add_argument("--num_samples", type=int, default=120)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 15, 31])
    ap.add_argument("--threshold_abs", type=float, default=20.0)
    ap.add_argument("--group_size", type=int, default=20, help="Samples per group for IoU.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--device_map", default="auto", help='device_map for from_pretrained (e.g., "auto", "balanced")')
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"], help="Model dtype")
    ap.add_argument("--output_dir", default="out_activation_stats")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    print(f"Loading model from {args.model_path} on {args.device} (device_map={args.device_map}, dtype={dtype}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device_map,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    # 替换为 PhaseQuant V1 复数 QAT 版本（不改 lm_head）
    replace_modules_for_qat(model, "complex_phase_v1", skip_lm_head=True)
    convert_to_inference_mode(model)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    # Pick modules
    q_modules = find_target_modules(model, args.layers, "self_attn.q_proj")
    g_modules = find_target_modules(model, args.layers, "mlp.gate_proj")
    target_modules: Dict[str, nn.Linear] = {**q_modules, **g_modules}
    if not target_modules:
        print("No target modules found. Check layer indices and names.")
        return
    hidden_size = next(iter(target_modules.values())).in_features
    print(f"Found {len(target_modules)} modules, hidden_size={hidden_size}")

    # Stats per module
    stats = {}
    for name in target_modules:
        stats[name] = {
            "sample_max_abs": [],  # list of per-sample max_abs tensors (cpu)
        }

    # Hook to capture pre-activation input
    captured = {}

    def make_hook(name):
        def hook(module, inputs):
            captured[name] = inputs[0].detach()
        return hook

    handles = []
    for name, module in target_modules.items():
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    # Load dataset
    if args.dataset == "wikitext":
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        texts = ds["text"]
    else:
        ds = load_dataset("c4", "en", split="train", streaming=True)
        texts = (ex["text"] for ex in ds)

    # Iterate samples
    total_samples = 0
    for text in texts:
        if text is None or len(str(text).strip()) == 0:
            continue
        total_samples += 1
        if total_samples > args.num_samples:
            break
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=args.seq_len,
            padding="max_length",
        )
        enc = {k: v.to(args.device) for k, v in enc.items()}
        attn_mask = enc.get("attention_mask", None)
        with torch.no_grad():
            _ = model(**enc)

        # process captured activations
        for name, act in captured.items():
            # act shape: [batch, seq, hidden]
            flat = act.view(-1, act.size(-1))
            if attn_mask is not None:
                mask_flat = attn_mask.view(-1).bool()
                flat = flat[mask_flat]
            max_abs = flat.abs().max(dim=0).values  # [hidden]
            stats[name]["sample_max_abs"].append(max_abs.cpu())

        captured.clear()

    # Remove hooks
    for h in handles:
        h.remove()

    # Prepare outputs
    for name in target_modules:
        mod_stats = stats[name]
        sample_max = torch.stack(mod_stats["sample_max_abs"], dim=0).to(torch.float32)  # [num_samples, hidden]
        max_abs = sample_max.max(dim=0).values  # [hidden]

        # dynamic threshold (mean+3std) for reporting
        mean = max_abs.mean().item()
        std = max_abs.std().item()
        dyn_thr = mean + 3 * std
        dyn_outliers = (max_abs > dyn_thr).nonzero(as_tuple=False).view(-1).tolist()

        # coverage / exceed based on dynamic threshold
        exceed = (sample_max > dyn_thr).sum(dim=0)  # counts per channel
        coverage = exceed.float() / total_samples

        # group IoU
        groups = []
        if args.group_size > 0:
            for i in range(0, total_samples, args.group_size):
                grp = sample_max[i : i + args.group_size]
                if grp.shape[0] == 0:
                    continue
                idx = torch.nonzero(grp.max(dim=0).values > dyn_thr, as_tuple=False).view(-1).tolist()
                groups.append(set(idx))
        iou = 0.0
        inter_list = []
        union_size = 0
        if len(groups) >= 2:
            inter = set.intersection(*groups) if groups else set()
            union = set.union(*groups) if groups else set()
            iou = len(inter) / len(union) if len(union) > 0 else 0.0
            inter_list = sorted(inter)
            union_size = len(union)

        # Top-K
        k = 20
        topk_vals, topk_idx = torch.topk(max_abs, k=min(k, hidden_size))

        # CSV per module
        import pandas as pd  # local import to avoid top-level dep if unused

        df = pd.DataFrame(
            {
                "channel": list(range(hidden_size)),
                "max_abs": max_abs.float().cpu().numpy(),
                "coverage": coverage.float().cpu().numpy(),
                "exceed_count": exceed.float().cpu().numpy(),
            }
        )
        csv_path = out_dir / f"{name.replace('.', '_')}_stats.csv"
        df.to_csv(csv_path, index=False)

        # Markdown summary
        md_lines = []
        md_lines.append(f"# Activation outlier report for {name}")
        md_lines.append(f"- samples: {total_samples}")
        md_lines.append(f"- threshold_abs: {args.threshold_abs}")
        md_lines.append(f"- dyn_threshold (mean+3std): {dyn_thr:.4f} (mean={mean:.4f}, std={std:.4f})")
        md_lines.append(f"- groups: {len(groups)}, IoU across groups: {iou:.4f}")
        if len(groups) >= 2:
            md_lines.append(f"- intersection count: {len(inter_list)} / union {union_size}")
            md_lines.append(f"- intersection indices: {inter_list}")
        md_lines.append("")
        md_lines.append("## Top-K channels by max_abs")
        for idx, val in zip(topk_idx.tolist(), topk_vals.tolist()):
            md_lines.append(f"- channel {idx}: {val:.4f}, coverage={coverage[idx]:.4f}")
        md_lines.append("")
        md_lines.append("## Dynamic outlier channels (mean+3std)")
        md_lines.append(f"- count: {len(dyn_outliers)}")
        md_lines.append(f"- indices: {dyn_outliers}")

        md_path = out_dir / f"{name.replace('.', '_')}_report.md"
        md_path.write_text("\n".join(md_lines))
        print(f"Saved {csv_path}")
        print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
