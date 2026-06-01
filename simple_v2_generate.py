#!/usr/bin/env python
# coding: utf-8
"""
简化版：指定若干层，将其中的 q/k/v/o_proj 以及 gate/up/down_proj 替换为 complex_phase_v2，
然后直接用 HF generate 做一次 prefill+decode，输出完整文本。
"""

import argparse
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from model_module.qat_modules import (
    QATLinearComplexPhaseV2,
    convert_to_inference_mode,
)


def _replace_linear(orig_linear, TargetClass):
    """拷贝权重/偏置到新的 Linear 子类"""
    new_linear = TargetClass(
        orig_linear.in_features,
        orig_linear.out_features,
        bias=orig_linear.bias is not None,
        device=orig_linear.weight.device,
        dtype=orig_linear.weight.dtype,
    )
    new_linear.weight.data.copy_(orig_linear.weight.data)
    if orig_linear.bias is not None:
        new_linear.bias.data.copy_(orig_linear.bias.data)
    return new_linear


def replace_layers_with_v2(model, layers: List[int]):
    """只替换指定层的注意力 q/k/v/o 以及 mlp 的 gate/up/down"""
    for idx, layer in enumerate(model.model.layers):
        if idx not in layers:
            continue
        attn = layer.self_attn
        attn.q_proj = _replace_linear(attn.q_proj, QATLinearComplexPhaseV2)
        attn.k_proj = _replace_linear(attn.k_proj, QATLinearComplexPhaseV2)
        attn.v_proj = _replace_linear(attn.v_proj, QATLinearComplexPhaseV2)
        attn.o_proj = _replace_linear(attn.o_proj, QATLinearComplexPhaseV2)

        mlp = layer.mlp
        mlp.gate_proj = _replace_linear(mlp.gate_proj, QATLinearComplexPhaseV2)
        mlp.up_proj = _replace_linear(mlp.up_proj, QATLinearComplexPhaseV2)
        mlp.down_proj = _replace_linear(mlp.down_proj, QATLinearComplexPhaseV2)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--attn_impl", default=None)
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 15, 31], help="要替换的层索引（0-based）")
    ap.add_argument("--prompt", type=str, default="Hello, how are you?")
    ap.add_argument("--max_new_tokens", type=int, default=32)
    args = ap.parse_args()

    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]

    print(f"Loading {args.model_path} dtype={dtype} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device_map,
        attn_implementation=args.attn_impl,
        trust_remote_code=True,
    )

    # 替换指定层
    replace_layers_with_v2(model, args.layers)
    # 固化为推理版
    convert_to_inference_mode(model)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    enc = tokenizer(args.prompt, return_tensors="pt")
    enc = {k: v.to(model.device) for k, v in enc.items()}

    gen = model.generate(
        **enc,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    text = tokenizer.decode(gen[0], skip_special_tokens=True).strip()
    print("Prompt :", args.prompt)
    print("Generated:", text if text else "<empty>")


if __name__ == "__main__":
    main()
