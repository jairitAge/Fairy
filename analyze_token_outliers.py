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
    ap.add_argument("--dump_first_tokens", type=int, default=0, help="若>0，保存首条样本前N个token的|activation|分布图（heatmap PNG）。")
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
    k_modules = find_target_modules(model, args.layers, "self_attn.k_proj")
    g_modules = find_target_modules(model, args.layers, "mlp.gate_proj")
    target_modules: Dict[str, nn.Linear] = {**q_modules, **k_modules, **g_modules}
    if not target_modules:
        print("No target modules found.")
        return
    hidden_size = next(iter(target_modules.values())).in_features
    print(f"Found {len(target_modules)} modules, hidden_size={hidden_size}")

    # storage per module: list of tensors [tokens, hidden]
    collected = {name: [] for name in target_modules}
    first_sample_tokens = {}  # optional: store first sample's tokens per module

    captured = {}

    def make_hook(name):
        def hook(module, inputs):
            captured[name] = inputs[0].detach()
        return hook

    handles = [module.register_forward_pre_hook(make_hook(name)) for name, module in target_modules.items()]

    # dataset 
    # 本地dataset可能会出现未知问题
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
            # 保存首条样本的前N个token激活
            if total_samples == 1 and args.dump_first_tokens > 0 and name not in first_sample_tokens:
                first_sample_tokens[name] = flat[: args.dump_first_tokens].cpu().to(torch.float32)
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

        # 每个 channel 的自身统计
        mean_abs = abs_tok.mean(dim=0)                    # [hidden]
        std_abs = abs_tok.std(dim=0, unbiased=False)      # [hidden]

        # 整体/前2048/后2048 的方差（flatten 后）
        front_len = min(2048, abs_tok.shape[1])
        back_len = min(2048, abs_tok.shape[1])
        var_all = abs_tok.var(unbiased=False).item()
        var_front = abs_tok[:, :front_len].var(unbiased=False).item()
        var_back = abs_tok[:, -back_len:].var(unbiased=False).item()
        front_slice_all = abs_tok[:, :front_len]
        back_slice_all = abs_tok[:, -back_len:]
        front_mean = front_slice_all.mean()
        front_std = front_slice_all.std(unbiased=False)
        front_thr = front_mean + 3 * front_std
        back_mean = back_slice_all.mean()
        back_std = back_slice_all.std(unbiased=False)
        back_thr = back_mean + 3 * back_std
        # 逐通道的“超阈值占比”，用与全局相同的 coverage_threshold 判定大值通道
        front_over_cov = (front_slice_all > front_thr).float().mean(dim=0)  # [front_len]
        back_over_cov = (back_slice_all > back_thr).float().mean(dim=0)     # [back_len]
        front_big_mask = front_over_cov >= args.coverage_threshold
        back_big_mask = back_over_cov >= args.coverage_threshold
        front_big_count = int(front_big_mask.sum().item())
        back_big_count = int(back_big_mask.sum().item())
        # 前/后 2048 内同时为“大值”通道（两侧各自超过均值+3std 且占比>=coverage_threshold）
        pair_len = min(front_len, back_len)
        both_over_idx = [int(i) for i in range(pair_len) if front_big_mask[i] and back_big_mask[i]]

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
                "mean_abs": mean_abs.numpy(),
                "std_abs": std_abs.numpy(),
                "coverage": coverage.numpy(),
                "exceed_count": exceed.numpy(),
                "avg_token_thr_global": [token_thr.mean().item()] * hidden_size,
                "std_token_thr_global": [token_thr.std(unbiased=False).item()] * hidden_size,
            }
        )
        csv_path = out_dir / f"{name.replace('.', '_')}_token_stats.csv"
        df.to_csv(csv_path, index=False)

        # 可选：首条样本前N token的分布（直方图 + 前/后2048热力图）
        first_tokens_png = None
        first_tokens_heatmap = None
        first_tokens_minmax = []
        if args.dump_first_tokens > 0 and name in first_sample_tokens:
            tok_block = first_sample_tokens[name].abs()  # [T, H]
            import matplotlib.pyplot as plt
            from matplotlib.lines import Line2D
            import numpy as np
            T = tok_block.shape[0]

            # 1) 直方图
            fig, axes = plt.subplots(T, 1, figsize=(8, 2.2 * T), constrained_layout=True)
            if T == 1:
                axes = [axes]
            for i, ax in enumerate(axes):
                vals = tok_block[i].numpy()
                counts, bins, _ = ax.hist(vals, bins=60, color="steelblue", alpha=0.8)
                ax.set_ylabel("freq (log)")
                ax.set_yscale("log")
                ymin, ymax_curr = ax.get_ylim()
                ax.set_ylim(bottom=max(ymin, 1e-3))
                ax.set_title(f"token {i} |activation| (channels)")
                ax.set_xlabel("|activation|")
                for c, l, r in zip(counts, bins[:-1], bins[1:]):
                    if c <= 0:
                        continue
                    x_mid = 0.5 * (l + r)
                    ax.text(x_mid, c, f"{int(c)}", ha="center", va="bottom", fontsize=6, rotation=90)
                ymax = ax.get_ylim()[1]
                if vals.shape[0] > 0:
                    k = min(10, vals.shape[0])
                    sorted_idx = np.argsort(vals)
                    min_vals = vals[sorted_idx[:k]]
                    max_vals = vals[sorted_idx[-k:]]
                    total_len = vals.shape[0]
                    front_slice = vals[: min(2048, total_len)]
                    back_slice = vals[-min(2048, total_len):]
                    front_sorted = np.sort(front_slice)
                    back_sorted = np.sort(back_slice)
                    front_bottom10 = front_sorted[: min(10, front_sorted.size)].tolist()
                    front_top10 = front_sorted[-min(10, front_sorted.size):].tolist()
                    back_bottom10 = back_sorted[: min(10, back_sorted.size)].tolist()
                    back_top10 = back_sorted[-min(10, back_sorted.size):].tolist()
                    sorted_desc = np.sort(vals)[::-1]
                    median_2048 = sorted_desc[2047] if sorted_desc.size >= 2048 else sorted_desc[sorted_desc.size // 2]

                    first_tokens_minmax.append({
                        "token": i,
                        "min": min_vals.tolist(),
                        "max": max_vals.tolist(),
                        "front_bottom10": front_bottom10,
                        "front_top10": front_top10,
                        "back_bottom10": back_bottom10,
                        "back_top10": back_top10,
                        "median_2048": float(median_2048),
                    })

                    ax.vlines(min_vals, 0, ymax, colors="green", linestyles="--", linewidth=1, label="min 10" if i == 0 else None)
                    ax.vlines(max_vals, 0, ymax, colors="red", linestyles="--", linewidth=1, label="max 10" if i == 0 else None)
                    ax.axvline(median_2048, color="orange", linestyle=":", linewidth=1.2, label="median(2048th)" if i == 0 else None)
                    ax.text(median_2048, ymax * 0.8, f"med={median_2048:.3f}", color="orange", fontsize=7, rotation=90, ha="right", va="center")

            handles = [
                Line2D([0], [0], color="steelblue", lw=6, alpha=0.6, label="hist"),
                Line2D([0], [0], color="red", lw=1, ls="--", label="max 10"),
                Line2D([0], [0], color="green", lw=1, ls="--", label="min 10"),
                Line2D([0], [0], color="orange", lw=1.2, ls=":", label="median (2048th)"),
            ]
            axes[0].legend(handles=handles, loc="upper right", fontsize=8)
            first_tokens_png = out_dir / f"{name.replace('.', '_')}_first_tokens_hist.png"
            fig.savefig(first_tokens_png, dpi=200)
            plt.close(fig)

            # 2) 前/后 2048 通道热力图（首样本前 N 个 token）
            front2048 = tok_block[:, : min(2048, tok_block.shape[1])].numpy()
            back2048 = tok_block[:, -min(2048, tok_block.shape[1]):].numpy()
            fig2, axes2 = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
            im0 = axes2[0].imshow(front2048, aspect="auto", cmap="viridis")
            axes2[0].set_title("front 2048 channels")
            axes2[0].set_xlabel("channel")
            axes2[0].set_ylabel("token index (first sample)")
            fig2.colorbar(im0, ax=axes2[0], fraction=0.046, pad=0.04)
            im1 = axes2[1].imshow(back2048, aspect="auto", cmap="viridis")
            axes2[1].set_title("back 2048 channels")
            axes2[1].set_xlabel("channel")
            axes2[1].set_ylabel("token index (first sample)")
            fig2.colorbar(im1, ax=axes2[1], fraction=0.046, pad=0.04)
            first_tokens_heatmap = out_dir / f"{name.replace('.', '_')}_first_tokens_heatmap.png"
            fig2.savefig(first_tokens_heatmap, dpi=200)
            plt.close(fig2)

            # 3) 前/后 2048 通道比值折线（首样本第一个 token）
            ratio_png = None
            if tok_block.shape[1] >= 2:
                token0 = tok_block[0].numpy()
                f_len = min(2048, token0.shape[0])
                b_len = min(2048, token0.shape[0])
                ratio_len = min(f_len, b_len)
                if ratio_len > 0:
                    front_vec = token0[:ratio_len]
                    back_vec = token0[-ratio_len:]
                    eps = 1e-8
                    ratio = front_vec / (back_vec + eps)
                    # 为了可视化清晰，使用 log 轴并避免 0：截断到一个很小的正数
                    ratio_plot = np.clip(ratio, 1e-12, None)
                    import matplotlib.pyplot as plt
                    fig3, ax3 = plt.subplots(figsize=(9, 2.8))
                    ax3.plot(range(ratio_len), ratio_plot, color="purple", linewidth=1)
                    ax3.set_yscale("log")
                    ax3.set_title("front/back 2048 ratio (token0, log scale)")
                    ax3.set_xlabel("channel idx (0-2047)")
                    ax3.set_ylabel("front/back (log)")
                    # 标注全局最大/最小
                    r_max = ratio_plot.max()
                    r_min = ratio_plot.min()
                    ax3.text(0.01, 0.95, f"max={r_max:.2e}", transform=ax3.transAxes, fontsize=8, va="top")
                    ax3.text(0.01, 0.88, f"min={r_min:.2e}", transform=ax3.transAxes, fontsize=8, va="top")
                    ratio_png = out_dir / f"{name.replace('.', '_')}_front_back_ratio.png"
                    fig3.savefig(ratio_png, dpi=200)
                    plt.close(fig3)

        md_lines = []
        md_lines.append(f"# Token outlier report for {name}")
        md_lines.append(f"- samples: {total_samples}")
        md_lines.append(f"- tokens (non-pad): {total_tokens}")
        md_lines.append(f"- dyn_threshold: per-token mean+3std (每个 token 有自己的阈值)")
        md_lines.append(f"  - avg_token_thr: {token_thr.mean().item():.6f}")
        md_lines.append(f"  - std_token_thr: {token_thr.std(unbiased=False).item():.6f}")
        md_lines.append(f"- coverage_threshold: {args.coverage_threshold}")
        md_lines.append(f"- variance (all channels): {var_all:.6f}")
        md_lines.append(f"- variance (front 2048): {var_front:.6f}")
        md_lines.append(f"- variance (back 2048): {var_back:.6f}")
        md_lines.append(f"- big-value count (front 2048): {front_big_count}")
        md_lines.append(f"- big-value count (back 2048): {back_big_count}")
        md_lines.append(f"- big-value paired idx (front/back both exceed their own mean+3std): {both_over_idx}")
        if first_tokens_png:
            md_lines.append(f"- first {args.dump_first_tokens} tokens histograms: {first_tokens_png.name}")
        if first_tokens_heatmap:
            md_lines.append(f"- first {args.dump_first_tokens} tokens heatmap (front/back 2048): {first_tokens_heatmap.name}")
        if 'ratio_png' in locals() and ratio_png is not None:
            md_lines.append(f"- front/back 2048 ratio (token0): {ratio_png.name}")
        if first_tokens_minmax:
            md_lines.append(f"- first tokens min/max (per token, top/bottom 10 |activation| across channels, with halves/median):")
            for rec in first_tokens_minmax:
                md_lines.append(f"  - token {rec['token']}: min10={rec['min']}, max10={rec['max']}")
                md_lines.append(f"    front2048 bottom10={rec['front_bottom10']}, top10={rec['front_top10']}")
                md_lines.append(f"    back2048  bottom10={rec['back_bottom10']}, top10={rec['back_top10']}")
                md_lines.append(f"    median_2048th={rec['median_2048']:.6f}")
        md_lines.append("")
        md_lines.append("## Top-K channels by coverage")
        for idx, cov in zip(topk_idx.tolist(), topk_cov.tolist()):
            md_lines.append(f"- channel {idx}: coverage={cov:.4f}, mean_abs={mean_abs[idx]:.4f}, std_abs={std_abs[idx]:.4f}")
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
