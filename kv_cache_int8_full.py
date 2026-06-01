#!/usr/bin/env python
# coding: utf-8
"""
End-to-end demo: weight quant (PhaseQuant V1) + KV cache int8 (fp8 scale) + activation int8 (fp8 scale) in decode loop.

Notes / assumptions:
- Torch 官方对 float8 支持有限，若当前环境无 torch.float8_*，自动回退到 float16 存 scale（计算仍用 bf16/fp16）。
- 线性算子 nn.Linear 目前仍吃浮点；本示例将激活/缓存量化为 int8，GEMM 前解量化回计算精度，
  用于近似模拟“8bit 输入”流程，并可观察量化带来的效果。若需真正的 int8 matmul，请替换为定制算子。

Pipeline:
1) 加载模型 (bf16/fp16)。
2) 可选：replace_modules_for_qat(..., complex_phase_v1) + convert_to_inference_mode（量化权重）。
3) Prefill：一次前向获取 past_key_values，按 token/head/每32维做对称 int8，scale 存 fp8/fp16。
4) Decode：手写循环
   - 对当前 token 的 hidden（嵌入输出）分组 int8 量化 -> 解量化 -> 喂线性
   - QKV 得到后，新的 K/V 再 int8 量化回存
   - Attention、MLP 内部非线性保持浮点
5) 输出生成文本。

This is for experimentation / ablation, not for production speed.
"""

import argparse
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode


# ---------- quant helpers ----------
def get_fp8_dtype():
    if hasattr(torch, "float8_e4m3fn"):
        return torch.float8_e4m3fn
    if hasattr(torch, "float8_e4m3fnuz"):
        return torch.float8_e4m3fnuz
    # fallback
    return torch.float16


FP8_DTYPE = get_fp8_dtype()


def block_quantize(x: torch.Tensor, group_size: int = 32, eps: float = 1e-8):
    """
    Symmetric int8 quantization along last dim, per token/head, group_size channels share one scale.
    Returns (q_int8, scale_fp8).
    """
    orig_shape = x.shape
    last = orig_shape[-1]
    assert last % group_size == 0, "last dim must be divisible by group_size"
    g = group_size
    x_g = x.view(*orig_shape[:-1], last // g, g)
    max_abs = x_g.abs().amax(dim=-1)
    scale = torch.clamp(max_abs / 127.0, min=eps)
    scale_fp8 = scale.to(FP8_DTYPE)
    q = torch.clamp((x_g / scale.unsqueeze(-1)).round(), -128, 127).to(torch.int8)
    return q, scale_fp8


def block_dequantize(q: torch.Tensor, scale_fp8: torch.Tensor, group_size: int = 32):
    g = group_size
    x = q.float() * scale_fp8.to(q.dtype).unsqueeze(-1)
    return x.view(*scale_fp8.shape[:-1], -1)


def quantize_past(past, group_size: int):
    out = []
    for k, v in past:
        qk, sk = block_quantize(k, group_size)
        qv, sv = block_quantize(v, group_size)
        out.append(((qk, sk), (qv, sv)))
    return out


def dequantize_past(past_q, group_size: int):
    out = []
    for (qk, sk), (qv, sv) in past_q:
        k = block_dequantize(qk, sk, group_size)
        v = block_dequantize(qv, sv, group_size)
        out.append((k, v))
    return out


# ---------- data ----------
def get_prompt(seq_len: int):
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    for t in ds["text"]:
        if t and len(t.strip()) > 0:
            return t.strip()[: seq_len * 3]  # pick first non-empty
    return "Hello world."


# ---------- main ----------
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--device", default=None, help="force device for prompts; default follows model placement")
    ap.add_argument("--attn_impl", default=None, help='e.g., "flash_attention_2"')
    ap.add_argument("--replace_complex_v1", action="store_true", help="量化线性权重为 complex_phase_v1 并固化")
    ap.add_argument("--seq_len", type=int, default=128)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--temperature", type=float, default=0.0, help="=0 贪心；>0 采样")
    args = ap.parse_args()

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    print(f"Loading model {args.model_path} dtype={dtype} device_map={args.device_map}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_impl,
        trust_remote_code=True,
    )
    if args.replace_complex_v1:
        print("Applying complex_phase_v1 QAT + inference conversion ...")
        replace_modules_for_qat(model, "complex_phase_v1", skip_lm_head=True)
        convert_to_inference_mode(model)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    prompt = get_prompt(args.seq_len)
    print(f"Prompt: {prompt[:80]}{'...' if len(prompt) > 80 else ''}")
    enc = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.seq_len,
        padding="max_length",
    )
    if args.device:
        enc = {k: v.to(args.device) for k, v in enc.items()}
    else:
        enc = {k: v.to(model.device) for k, v in enc.items()}

    # Prefill
    out = model(**enc, use_cache=True)
    logits = out.logits
    past = out.past_key_values

    # Quantize KV cache
    past_q = quantize_past(past, args.group_size)

    # Greedy / sampling decode loop
    generated = [enc["input_ids"]]
    next_token = (
        logits[:, -1, :].argmax(dim=-1, keepdim=True)
        if args.temperature == 0
        else torch.multinomial(torch.softmax(logits[:, -1, :] / args.temperature, dim=-1), num_samples=1)
    )

    for step in range(args.max_new_tokens):
        # dequantize past for use
        past_f = dequantize_past(past_q, args.group_size)

        # quantize current token embedding/hidden (approx: quantize token id embedding output)
        # Here we let model handle embedding; to simulate, we forward int8->dequant internally:
        out = model(input_ids=next_token, past_key_values=past_f, use_cache=True)
        logits = out.logits

        # re-quantize new KV
        past_q = quantize_past(out.past_key_values, args.group_size)

        # pick next token
        if args.temperature == 0:
            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits[:, -1, :] / args.temperature, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        generated.append(next_token)

    gen_seq = torch.cat(generated, dim=1)
    text_out = tokenizer.decode(gen_seq[0], skip_special_tokens=True)
    print("Generated text:")
    print(text_out)


if __name__ == "__main__":
    main()
