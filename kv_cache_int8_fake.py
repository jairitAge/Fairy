#!/usr/bin/env python
# coding: utf-8
"""
Fake-int8 attention (per-token, per-32 group) with fake-fp8 scales (e4m3 clamp, stored fp16).
- Q/K/V 投影后量化，scores 计算前解量化；softmax 后再量化；再解量化与 V 相乘。
- 线性层可选替换为 complex_phase_v2_split。
"""

import argparse
from typing import List

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
try:
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
except ImportError:
    def rotate_half(x):
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)
        return q_embed, k_embed
    
from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode
from model_module.quantization import (
    fake_fp8_e4m3,
    fake_fp8_e4m3_rescaled,
    fake_fp8_e4m3_rescaled_safe,
    fake_fp8_e4m3_twolevel_grid,
)


def block_quant_int8(x: torch.Tensor, group_size: int = 32, eps: float = 1e-8):
    """
    对称 int8，沿最后一维每 group_size 分组；返回 (q_int8, scale_fake_fp8)。
    """
    last = x.shape[-1]
    g = group_size
    if last % g != 0:
        # 尾组单独一组
        pad = g - last % g
        x_pad = F.pad(x, (0, pad), value=0.0)
    else:
        pad = 0
        x_pad = x
    new_last = x_pad.shape[-1]
    x_g = x_pad.view(*x_pad.shape[:-1], new_last // g, g)
    max_abs = x_g.abs().amax(dim=-1)
    scale = torch.clamp(max_abs / 127.0, min=eps)
    scale_fp8 = fake_fp8_e4m3_rescaled(scale)
    q = torch.clamp((x_g / scale.unsqueeze(-1)).round(), -128, 127).to(torch.int8)
    return q, scale_fp8, pad


def block_dequant_int8(q: torch.Tensor, scale_fp8: torch.Tensor, pad: int, group_size: int = 32, out_last: int | None = None):
    # 保持 scale 为浮点精度（假 fp8 存 bf16），避免被截断到 int8
    x = q.float() * scale_fp8.to(device=q.device).unsqueeze(-1)
    x = x.view(*scale_fp8.shape[:-1], -1)
    if pad > 0:
        x = x[..., :-pad]
    if out_last is not None and x.shape[-1] != out_last:
        x = x[..., :out_last]
    return x.to(dtype=torch.bfloat16)


def block_quant_int8_per_channel(v: torch.Tensor, group_tokens: int = 32, eps: float = 1e-8):
    """
    针对 V: 输入形状 [B,H,L,D]，对每个 channel 跨 token 按 group_tokens 分组量化：
    - 每个 (B,H,G,D) 组在该 token 组内取 max_abs 得到 scale
    - 返回 q_int8[B,H,L_pad,D]，scale_fp8[B,H,G,D]，以及 L 维的 pad
    """
    B, H, L, D = v.shape
    pad = (group_tokens - L % group_tokens) % group_tokens
    if pad > 0:
        v = F.pad(v, (0, 0, 0, pad))  # pad on L dimension
    Lp = v.shape[2]
    G = Lp // group_tokens
    v_g = v.view(B, H, G, group_tokens, D)        # [B,H,G,T,D]
    max_abs = v_g.abs().amax(dim=3)               # [B,H,G,D]
    scale = torch.clamp(max_abs / 127.0, min=eps)
    scale_fp8 = fake_fp8_e4m3_rescaled(scale)
    q = torch.clamp((v_g / scale.unsqueeze(3)).round(), -128, 127).to(torch.int8)
    q = q.view(B, H, Lp, D)
    return q, scale_fp8, pad


def block_dequant_int8_per_channel(q: torch.Tensor, scale_fp8: torch.Tensor, pad: int, group_tokens: int = 32, out_L: int | None = None):
    B, H, Lp, D = q.shape
    G = scale_fp8.shape[2]
    q_g = q.view(B, H, G, group_tokens, D)
    x = q_g.float() * scale_fp8.to(device=q.device).unsqueeze(3)
    x = x.view(B, H, Lp, D)
    if pad > 0:
        x = x[:, :, :-pad, :]
    if out_L is not None and x.shape[2] != out_L:
        x = x[:, :, :out_L, :]
    return x.to(dtype=torch.bfloat16)

def block_quant_int4(x: torch.Tensor, group_size: int = 32, eps: float = 1e-8):
    """
    对称 int4，沿最后一维分组；返回 (q_int4, scale_fake_fp8)。
    量化区间 [-8, 7]，scale = max_abs / 7。
    """
    last = x.shape[-1]
    g = group_size
    if last % g != 0:
        pad = g - last % g
        x_pad = F.pad(x, (0, pad), value=0.0)
    else:
        pad = 0
        x_pad = x
    new_last = x_pad.shape[-1]
    x_g = x_pad.view(*x_pad.shape[:-1], new_last // g, g)
    max_abs = x_g.abs().amax(dim=-1)
    scale = torch.clamp(max_abs / 7.0, min=eps)
    scale_fp8 = fake_fp8_e4m3_rescaled(scale)
    q = torch.clamp((x_g / scale_fp8.unsqueeze(-1)).round(), -8, 7).to(torch.int8)
    return q, scale_fp8, pad


def block_dequant_int4(q: torch.Tensor, scale_fp8: torch.Tensor, pad: int, group_size: int = 32, out_last: int | None = None):
    """
    与 block_quant_int4 配套的反量化；输出 bf16。
    """
    x = q.float() * scale_fp8.to(device=q.device).unsqueeze(-1)
    x = x.view(*scale_fp8.shape[:-1], -1)
    if pad > 0:
        x = x[..., :-pad]
    if out_last is not None and x.shape[-1] != out_last:
        x = x[..., :out_last]
    return x.to(dtype=torch.bfloat16)

def block_quant_int4_per_channel(v: torch.Tensor, group_tokens: int = 32, eps: float = 1e-8):
    """
    针对 V 的对称 int4 量化：输入 [B,H,L,D]，按 token 维每 group_tokens 一组共享 scale。
    量化区间 [-8,7]，scale = max_abs / 7。
    """
    B, H, L, D = v.shape
    pad = (group_tokens - L % group_tokens) % group_tokens
    if pad > 0:
        v = F.pad(v, (0, 0, 0, pad))
    Lp = v.shape[2]
    G = Lp // group_tokens
    v_g = v.view(B, H, G, group_tokens, D)
    max_abs = v_g.abs().amax(dim=3)               # [B,H,G,D]
    scale = torch.clamp(max_abs / 7.0, min=eps)
    scale_fp8 = fake_fp8_e4m3_rescaled(scale)
    q = torch.clamp((v_g / scale.unsqueeze(3)).round(), -8, 7).to(torch.int8)
    q = q.view(B, H, Lp, D)
    return q, scale_fp8, pad


def block_dequant_int4_per_channel(q: torch.Tensor, scale_fp8: torch.Tensor, pad: int, group_tokens: int = 32, out_L: int | None = None):
    """
    与 block_quant_int4_per_channel 配套的反量化，输出 bf16。
    """
    B, H, Lp, D = q.shape
    G = scale_fp8.shape[2]
    q_g = q.view(B, H, G, group_tokens, D)
    x = q_g.float() * scale_fp8.to(device=q.device).unsqueeze(3)
    x = x.view(B, H, Lp, D)
    if pad > 0:
        x = x[:, :, :-pad, :]
    if out_L is not None and x.shape[2] != out_L:
        x = x[:, :, :out_L, :]
    return x.to(dtype=torch.bfloat16)

# ---- attention patch ----
def make_fake_attn_forward(orig_attn, group_size: int, rotary_emb=None):
    """
    orig_attn: 原 SelfAttention 模块 (需有 q_proj/k_proj/v_proj/o_proj)
    """
    def forward(hidden_states, attention_mask=None, position_ids=None, past_key_value=None, **kwargs):
        output_attentions = kwargs.get("output_attentions", False)
        bsz, q_len, hidden_size = hidden_states.shape

        # 输入假量化（per token，32 通道一组）
        x_q, x_s, x_pad = block_quant_int8(hidden_states, group_size)
        hidden_states = block_dequant_int8(x_q, x_s, x_pad, group_size, out_last=hidden_size)
        hidden_states = hidden_states.to(dtype=orig_attn.q_proj.weight.dtype)

        # 投影
        q = orig_attn.q_proj(hidden_states)
        k = orig_attn.k_proj(hidden_states)
        v = orig_attn.v_proj(hidden_states)

        # reshape 为多头
        num_heads = getattr(orig_attn, "num_heads", None)
        if num_heads is None:
            num_heads = getattr(orig_attn, "n_heads", None)
        if num_heads is None and hasattr(orig_attn, "head_dim"):
            num_heads = orig_attn.k_proj.out_features // orig_attn.head_dim
        if num_heads is None:
            raise AttributeError("Cannot infer num_heads from attention module.")
        head_dim = k.shape[-1] // num_heads
        q_f = q.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)  # [B,H,L,D]
        k_f = k.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
        
        # 旋转位置编码（RoPE）：按 HF 标准流程生成 cos/sin，再旋转
        _rope = rotary_emb or getattr(orig_attn, "rotary_emb", None)
        if _rope is not None:
            cos, sin = _rope(k_f, position_ids)
            q_f, k_f = apply_rotary_pos_emb(q_f, k_f, cos, sin, unsqueeze_dim=1)
        else:
            raise RuntimeError("rotary_emb not found! RoPE will not be applied, results will be wrong.")
             
        # RoPE 之后再做假量化 Q/K（避免位置信息被量化前破坏）
        q_q, q_s, q_pad = block_quant_int8(q_f, group_size)
        k_q, k_s, k_pad = block_quant_int8(k_f, group_size)
        q_f = block_dequant_int8(q_q, q_s, q_pad, group_size)
        k_f = block_dequant_int8(k_q, k_s, k_pad, group_size)
        
        # 处理 KV cache
        if past_key_value is not None:
            pk, pv = past_key_value  # [B,H,Lpast,D]
            k_f = torch.cat([pk, k_f], dim=2)
            v = v.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
            v = torch.cat([pv, v], dim=2)
        else:
            v = v.view(bsz, q_len, num_heads, head_dim).transpose(1, 2)

        # 缩放 & scores
        q_f = q_f * orig_attn.scaling
        scores = torch.matmul(q_f, k_f.transpose(-1, -2))  # [B,H,L,L]
        
        # causal mask：当 HF 外层未传入 attention_mask 时，手动构建下三角 mask
        if attention_mask is not None:
            scores = scores + attention_mask
        else:
            total_len = scores.shape[-1]  # 包含 past 长度
            causal_mask = torch.triu(
                torch.full((q_len, total_len), float("-inf"), device=scores.device, dtype=scores.dtype),
                diagonal=total_len - q_len + 1,
            )
            scores = scores + causal_mask.unsqueeze(0).unsqueeze(0)
       
        """
        if not hasattr(orig_attn, '_debug_printed'):
            orig_attn._debug_printed = True
            print(f"[DEBUG] attention_mask is None: {attention_mask is None}")
            if attention_mask is not None:
                print(f"[DEBUG] attention_mask shape: {attention_mask.shape}, min: {attention_mask.min()}, max: {attention_mask.max()}")
            print(f"[DEBUG] scaling: {orig_attn.scaling}")
            print(f"[DEBUG] scores shape: {scores.shape}, min: {scores.min():.4f}, max: {scores.max():.4f}")
            print(f"[DEBUG] q_f shape after RoPE: {q_f.shape}")
            print(f"[DEBUG] k_f shape after RoPE: {k_f.shape}")
        if attention_mask is not None:
            scores = scores + attention_mask
        """
        
        # softmax（浮点）
        attn_probs = F.softmax(scores, dim=-1)

        # softmax 后行量化（每 query 行分组）
        ap_q, ap_s, ap_pad = block_quant_int8(attn_probs, group_size)
        attn_probs_f = block_dequant_int8(ap_q, ap_s, ap_pad, group_size, out_last=attn_probs.shape[-1])
        #attn_probs_f = attn_probs
        # 假量化 V（按 channel 分组，对序列维共享 scale）
        v_q, v_s, v_pad = block_quant_int8_per_channel(v, group_tokens=group_size)
        v_f = block_dequant_int8_per_channel(v_q, v_s, v_pad, group_tokens=group_size, out_L=k_f.shape[2])
        #v_f = v.to(dtype=attn_probs.dtype) 
        # 上下文
        context = torch.matmul(attn_probs_f, v_f)  # [B,H,L,D]
        context = context.transpose(1, 2).contiguous().view(bsz, q_len, hidden_size)

        # o_proj 保持浮点（若已替换为 split/two-stage，使用替换后的权重）
        context = context.to(dtype=orig_attn.o_proj.weight.dtype)
        out = orig_attn.o_proj(context)
        # 与 HF LlamaAttention 接口保持一致：
        # - flash_attention_2 路径返回 2 元组 (attn_output, present_kv)
        # - eager 路径返回 3 元组 (attn_output, attn_weights/None, present_kv)
        attn_weights = attn_probs_f if output_attentions else None
        present = (k_f, v_f)
        return out, attn_weights
    return forward


# ---- MLP patch ----
def make_fake_mlp_forward(orig_mlp, group_size: int):
    """
    对 MLP 输入做假量化（per-32 int8 + fake fp8 scale），再走原始 gate/up/down（可已替换为 split two-stage）。
    """
    def forward(hidden_states):
        # 输入假量化（per token, per-32 通道）
        x_q, x_s, x_pad = block_quant_int8(hidden_states, group_size)
        x_f = block_dequant_int8(x_q, x_s, x_pad, group_size, out_last=hidden_states.shape[-1])
        x_f = x_f.to(dtype=orig_mlp.gate_proj.weight.dtype)

        gate = orig_mlp.gate_proj(x_f)
        up = orig_mlp.up_proj(x_f)
        hidden = orig_mlp.act_fn(gate) * up

        h_q, h_s, h_pad = block_quant_int8(hidden, group_size)
        hidden_f = block_dequant_int8(h_q, h_s, h_pad, group_size, out_last=hidden.shape[-1])
        hidden_f = hidden_f.to(dtype=orig_mlp.down_proj.weight.dtype)
        
        out = orig_mlp.down_proj(hidden_f)
        return out
    return forward


def patch_mlp(model, layers: List[int], group_size: int):
    for idx, layer in enumerate(model.model.layers):
        if idx in layers:
            mlp = layer.mlp
            layer.mlp.forward = make_fake_mlp_forward(mlp, group_size)


def patch_attn(model, layers: List[int], group_size: int):
    rotary_emb = None
    if hasattr(model.model, "rotary_emb"):
        rotary_emb = model.model.rotary_emb
    for idx, layer in enumerate(model.model.layers):
        if idx in layers:
            attn = layer.self_attn
            rope = rotary_emb or getattr(layer, "rotary_emb", None) or getattr(attn, "rotary_emb", None)
            layer.self_attn.forward = make_fake_attn_forward(attn, group_size, rotary_emb=rope)


# ---- main demo ----
@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device_map", default="auto")
    ap.add_argument("--attn_impl", default=None)
    ap.add_argument("--replace_split_v2", action="store_true", help="用 complex_phase_v2_split 替换 Linear")
    ap.add_argument("--replace_split_v2_two_stage", action="store_true", help="用 complex_phase_v2_split_two_stage 替换 Linear（双阶段权重码）")
    ap.add_argument("--baseline_v2", action="store_true", help="基线：用 complex_phase_v2 替换 Linear（不走 fake 量化）")
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 15, 31], help="patch 哪些层的 attention / mlp")
    ap.add_argument("--group_size", type=int, default=32)
    ap.add_argument("--seq_len", type=int, default=0)
    ap.add_argument("--max_new_tokens", type=int, default=16)
    ap.add_argument("--debug_ids", action="store_true", help="打印新生成 token 的 id 及是否命中 EOS")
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
    if args.replace_split_v2_two_stage:
        replace_modules_for_qat(model, "complex_phase_v2_split_two_stage", skip_lm_head=True)
        convert_to_inference_mode(model)
    elif args.replace_split_v2:
        replace_modules_for_qat(model, "complex_phase_v2_split", skip_lm_head=True)
        convert_to_inference_mode(model)
    elif args.baseline_v2:
        replace_modules_for_qat(model, "complex_phase_v2", skip_lm_head=True)
        convert_to_inference_mode(model)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    # 若缺少 pad_token，则用 eos 填充，并确保 pad_token_id 不为 None
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    patch_attn(model, args.layers, args.group_size)
    patch_mlp(model, args.layers, args.group_size)

    prompt = "你好，最近怎么样？"
    # 不强制 padding/截断，按实际长度（batch=1）
    enc = tokenizer(prompt, return_tensors="pt", padding=False, truncation=False)
    enc = {k: v.to(model.device) for k, v in enc.items()}

    # 统一使用 HF generate（无论是否 patch），以便公平对比
    gen_out = model.generate(
        **enc,
        max_new_tokens=args.max_new_tokens,
        do_sample=True,
        temperature=0.8,
        top_p=0.9,
        use_cache=True,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    input_len = enc["input_ids"].shape[1]
    new_tokens = gen_out[0, input_len:]
    text = tokenizer.decode(gen_out[0], skip_special_tokens=True).strip()
    print("Generated:", text if text else "<empty>")
    if args.debug_ids:
        print("New token ids:", new_tokens.tolist())
        eos_id = tokenizer.eos_token_id
        if eos_id is not None:
            hits = [int(t == eos_id) for t in new_tokens]
            print(f"EOS id: {eos_id}, per-token eos_hit: {hits}")


if __name__ == "__main__":
    main()
