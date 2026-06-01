#!/usr/bin/env python
# coding: utf-8
"""
KV cache int8 quantization (per-token, per-32 weights group) with manual decode loop.

What it does:
- Load a HF causal LM checkpoint.
- Take prompts from wikitext (train split) or a custom text file.
- Prefill once, then decode max_new_tokens tokens manually (no model.generate),
  keeping use_cache=True.
- After each forward, quantize returned past_key_values:
    * group size = 32 along head_dim
    * symmetric int8 per group with scale = max_abs/127
  Store as (int8 tensor, scale) tuples.
- Before next step, dequantize back to float and feed to the model.

This demonstrates a per-token KV cache quant pipeline; memory saving is not the goal
(because we dequantize before reuse), but it shows the quantization math and lets you
measure quantization error if needed.

Usage (example):
  python kv_cache_int8.py \
    --model_path /root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2 \
    --dtype bfloat16 \
    --device cuda \
    --max_new_tokens 32 \
    --num_prompts 3 \
    --seq_len 128   
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode


def block_quantize(x: torch.Tensor, group_size: int = 32, eps: float = 1e-8):
    """
    Symmetric int8 quantization on the last dimension with group_size.
    Returns (q_int8, scale_float) where scale has shape [..., n_groups].
    """
    orig_shape = x.shape
    last = orig_shape[-1]
    assert last % group_size == 0, "head_dim must be divisible by group_size"
    g = group_size
    x_g = x.view(*orig_shape[:-1], last // g, g)
    max_abs = x_g.abs().amax(dim=-1)  # [..., n_groups]
    scale = torch.clamp(max_abs / 127.0, min=eps)
    q = torch.clamp((x_g / scale.unsqueeze(-1)).round(), -128, 127).to(torch.int8)
    return q, scale


def block_dequantize(q: torch.Tensor, scale: torch.Tensor, group_size: int = 32):
    g = group_size
    x = q.float() * scale.unsqueeze(-1)
    return x.view(*scale.shape[:-1], -1)


def quantize_past(past, group_size: int):
    """Quantize a list of past_key_values. Each layer: (k, v)."""
    out = []
    for k, v in past:
        qk, sk = block_quantize(k, group_size)
        qv, sv = block_quantize(v, group_size)
        out.append(((qk, sk), (qv, sv)))
    return out


def dequantize_past(past_q, group_size: int):
    """Dequantize quantized past_key_values back to float."""
    out = []
    for (qk, sk), (qv, sv) in past_q:
        k = block_dequantize(qk, sk, group_size)
        v = block_dequantize(qv, sv, group_size)
        out.append((k, v))
    return out


def prepare_prompts(num_prompts: int, seq_len: int):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    texts = [t for t in ds["text"] if t and len(t.strip()) > 0]
    return texts[:num_prompts]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--attn_impl", default=None, help='e.g., "flash_attention_2"')
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--num_prompts", type=int, default=1)
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--replace_complex_v1", action="store_true", help="量化线性层：替换为 complex_phase_v1 并固化推理权重")
    args = ap.parse_args()

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    print(f"Loading model {args.model_path} (dtype={dtype}, device_map={args.device_map}) ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_impl,
        trust_remote_code=True,
    )
    if args.replace_complex_v1:
        print("Replacing Linear -> complex_phase_v1 QAT and converting to inference ...")
        replace_modules_for_qat(model, "complex_phase_v1", skip_lm_head=False)
        convert_to_inference_mode(model)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    prompts = prepare_prompts(args.num_prompts, args.seq_len)
    for idx, text in enumerate(prompts):
        print(f"\n=== Prompt {idx} ===")
        print(text)
        enc = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=args.seq_len,
            padding="max_length",
        )
        enc = {k: v.to(model.device) for k, v in enc.items()}

        # Prefill
        out = model(**enc, use_cache=True)
        past = out.past_key_values

        # Quantize cache
        past_q = quantize_past(past, args.group_size)

        # Decode loop (greedy)
        generated = [enc["input_ids"]]
        next_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for step in range(args.max_new_tokens):
            past_f = dequantize_past(past_q, args.group_size)
            out = model(input_ids=next_token, past_key_values=past_f, use_cache=True)
            logits = out.logits[:, -1, :]
            next_token = logits.argmax(dim=-1, keepdim=True)
            generated.append(next_token)
            past_q = quantize_past(out.past_key_values, args.group_size)

        gen_seq = torch.cat(generated, dim=1)
        text_out = tokenizer.decode(gen_seq[0], skip_special_tokens=True)
        print("Generated:")
        print(text_out)


if __name__ == "__main__":
    main()
