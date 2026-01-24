"""
Per-token activation outlier probe for LLaMA-like models (q_proj / gate_proj).

What it does:
- Load a HF causal LM checkpoint.
- Optionally replace Linear with PhaseQuant V1 (complex) QAT modules.
- Run N prompts, capture the *input* to selected Linear layers for every token.
- For each layer/module:
    * compute per-channel mean/std over all tokens (abs value)
    * dynamic threshold = mean + 3*std
    * coverage = fraction of tokens whose abs activation exceeds the threshold
    * list "high-prob outlier" channels whose coverage >= coverage_threshold
- Emit:
    * CSV per module with channel-wise stats (mean, std, threshold, coverage, exceed_count)
    * Markdown summary with top-K coverage channels + high-prob set

Usage (example):
  python analyze_token_outliers.py \
    --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
    --dataset wikitext \
    --num_samples 50 \
    --seq_len 256 \
    --layers 0 15 31 \
    --replace_complex_v1 \
    --coverage_threshold 0.1 \
    --output_dir out_token_outliers
"""

import argparse
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
from datasets import load_dataset, load_from_disk, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode


def find_target_modules(model: nn.Module, target_layers: List[int], kind: str) -> Dict[str, nn.Linear]:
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
    ap.add_argument("--data_dir", default=None, help="本地数据目录：可为 wikitext 缓存根、单个 shard 目录(data-*.arrow)、或包含 wiki.train.raw 的目录")
    ap.add_argument("--num_samples", type=int, default=50)
    ap.add_argument("--seq_len", type=int, default=256)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 15, 31])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--output_dir", default="out_token_outliers")
    ap.add_argument("--coverage_threshold", type=float, default=0.1, help="Channels with coverage >= this are high-prob outliers.")
    ap.add_argument("--topk", type=int, default=20, help="Top-K channels by coverage to display.")
    ap.add_argument("--replace_complex_v1", action="store_true", help="Replace Linear with complex_phase_v1 QAT (skip lm_head).")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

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
    if args.replace_complex_v1:
        replace_modules_for_qat(model, "complex_phase_v1", skip_lm_head=True)
        convert_to_inference_mode(model)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    q_modules = find_target_modules(model, args.layers, "self_attn.q_proj")
    g_modules = find_target_modules(model, args.layers, "mlp.gate_proj")
    target_modules: Dict[str, nn.Linear] = {**q_modules, **g_modules}
    if not target_modules:
        print("No target modules found.")
        return
    hidden_size = next(iter(target_modules.values())).in_features
    print(f"Found {len(target_modules)} modules, hidden_size={hidden_size}")

    # storage per module: list of tensors [tokens, hidden]
    collected = {name: [] for name in target_modules}

    captured = {}

    def make_hook(name):
        def hook(module, inputs):
            captured[name] = inputs[0].detach()
        return hook

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in target_modules.items()]

    # dataset
    if args.dataset == "wikitext":
        if args.data_dir:
            data_dir_path = Path(args.data_dir)
            # 优先判断是否是 shard 目录（含 data-*.arrow）
            arrow_files = sorted(data_dir_path.glob("data-*.arrow"))
            if arrow_files:
                print(f"检测到 Arrow shard，Dataset.from_file: {arrow_files[0]}")
                ds = Dataset.from_file(str(arrow_files[0]))
                texts = ds["text"]
            elif (data_dir_path / "dataset_info.json").exists():
                print(f"检测到 Arrow 缓存，load_from_disk: {data_dir_path}")
                try:
                    ds_obj = load_from_disk(str(data_dir_path))
                except FileNotFoundError:
                    # 某些缓存目录需要递归查找 shard
                    arrow_files = sorted(data_dir_path.rglob("data-*.arrow"))
                    if arrow_files:
                        print(f"load_from_disk 失败，改用 Dataset.from_file: {arrow_files[0]}")
                        ds_obj = Dataset.from_file(str(arrow_files[0]))
                    else:
                        raise
                if hasattr(ds_obj, "keys"):
                    ds = ds_obj["train"] if "train" in ds_obj else list(ds_obj.values())[0]
                else:
                    ds = ds_obj
                texts = ds["text"]
            else:
                train_path = data_dir_path / "wiki.train.raw"
                if not train_path.exists():
                    raise FileNotFoundError(f"本地 wikitext 训练文件不存在: {train_path}")
                print(f"检测到 raw 文本，读取: {train_path}")
                ds = load_dataset("text", data_files={"train": str(train_path)}, split="train")
                texts = ds["text"]
        else:
            ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
            texts = ds["text"]
    else:
        ds = load_dataset("c4", "en", split="train", streaming=True)
        texts = (ex["text"] for ex in ds)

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

        for name, act in captured.items():
            flat = act.view(-1, act.size(-1))
            if attn_mask is not None:
                mask_flat = attn_mask.view(-1).bool()
                flat = flat[mask_flat]
            collected[name].append(flat.cpu().to(torch.float32))
        captured.clear()

    for h in handles:
        h.remove()

    import pandas as pd

    for name, chunks in collected.items():
        if not chunks:
            continue
        all_tokens = torch.cat(chunks, dim=0)  # [tokens, hidden]
        abs_tok = all_tokens.abs()
        # 每个 token 自己的阈值：对该 token 的所有 channel 求 mean/std
        token_mean = abs_tok.mean(dim=1)                  # [tokens]
        token_std = abs_tok.std(dim=1, unbiased=False)    # [tokens]
        token_thr = token_mean + 3 * token_std            # [tokens]

        # 按 channel 统计覆盖率：该 channel 在多少 token 上超过“该 token 的阈值”
        exceed = (abs_tok > token_thr.unsqueeze(1)).sum(dim=0)
        total_tokens = abs_tok.size(0)
        coverage = exceed.float() / total_tokens

        # high-prob channels
        high_prob_idx = (coverage >= args.coverage_threshold).nonzero(as_tuple=False).view(-1)
        topk_cov, topk_idx = torch.topk(coverage, k=min(args.topk, hidden_size))

        df = pd.DataFrame(
            {
                "channel": list(range(hidden_size)),
                "coverage": coverage.numpy(),
                "exceed_count": exceed.numpy(),
                "avg_token_thr": [token_thr.mean().item()] * hidden_size,
                "std_token_thr": [token_thr.std(unbiased=False).item()] * hidden_size,
            }
        )
        csv_path = out_dir / f"{name.replace('.', '_')}_token_stats.csv"
        df.to_csv(csv_path, index=False)

        md_lines = []
        md_lines.append(f"# Token outlier report for {name}")
        md_lines.append(f"- samples: {total_samples}")
        md_lines.append(f"- tokens (non-pad): {total_tokens}")
        md_lines.append(f"- dyn_threshold: per-token mean+3std (每个 token 有自己的阈值)")
        md_lines.append(f"  - avg_token_thr: {token_thr.mean().item():.6f}")
        md_lines.append(f"  - std_token_thr: {token_thr.std(unbiased=False).item():.6f}")
        md_lines.append(f"- coverage_threshold: {args.coverage_threshold}")
        md_lines.append("")
        md_lines.append("## Top-K channels by coverage")
        for idx, cov in zip(topk_idx.tolist(), topk_cov.tolist()):
            md_lines.append(f"- channel {idx}: coverage={cov:.4f}")
        md_lines.append("")
        md_lines.append("## High-probability outlier channels (coverage >= threshold)")
        md_lines.append(f"- count: {len(high_prob_idx)}")
        md_lines.append(f"- indices: {high_prob_idx.tolist()}")

        md_path = out_dir / f"{name.replace('.', '_')}_token_report.md"
        md_path.write_text("\n".join(md_lines))
        print(f"Saved {csv_path}")
        print(f"Saved {md_path}")


if __name__ == "__main__":
    main()
