#!/usr/bin/env python
# coding: utf-8
"""
Task evaluator for "our method" path, aligned with fake_int8_ppl.py integration:
1) load model (attn_implementation default None)
2) optional weight replacement (default complex_phase_v2_split_two_stage)
3) convert_to_inference_mode
4) apply fake-int8 patches from kv_cache_int8_fake (patch_attn + patch_mlp)
5) run lm-eval tasks via eval_utils.LMEvalAdaptor
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import sys
from typing import List, Optional

import numpy as np
import torch
from lm_eval import evaluator
from transformers import AutoModelForCausalLM, AutoTokenizer

# Make repo root importable.
# This file lives at repo root, so repo root == dirname(__file__).
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval.eval_utils import LMEvalAdaptor  # noqa: E402
from kv_cache_int8_fake import patch_attn, patch_mlp  # noqa: E402
from model_module.qat_modules import (  # noqa: E402
    QATLinearComplexPhaseV2SplitTwoStage,
    replace_modules_for_qat,
    convert_to_inference_mode,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ====== Config (modify as needed) ======
# Keep the same style as fake_int8_ppl.py (29-40)
hf_path = "/home/model"
device = "cuda:0"
ctx_size = 2048
group_size = 32

# choose one of: None / "complex_phase_v2" / "complex_phase_v2_split" / "complex_phase_v2_split_two_stage"
replace_method = "complex_phase_v2_split_two_stage"
skip_lm_head = False

tasks = "arc_easy,arc_challenge,hellaswag,piqa,winogrande"
batch_size = 16
num_fewshot = 0
attn_impl = None  # Align with fake_int8_ppl.py default (None)
layers = None     # comma separated; default patches all layers
output_path = "/home/Fairy/output/task_gs32_0224.json"

# Generation sanity check (print continuation before lm-eval)
gen_prompt = "Explain activation quantization and give two additional points:"
gen_max_new_tokens = 64
gen_do_sample = True
gen_temperature = 0.8
gen_top_p = 0.9
# =======================================


def _parse_layers(s: Optional[str], n_layers: int) -> List[int]:
    if s is None or str(s).strip() == "":
        return list(range(n_layers))
    parts = [p.strip() for p in str(s).split(",") if p.strip()]
    return [int(p) for p in parts]

def _parse_optional_str(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    ss = str(s).strip()
    if ss == "":
        return None
    if ss.lower() in {"none", "null"}:
        return None
    return ss


def _parse_attn_impl(s: Optional[str]) -> Optional[str]:
    return _parse_optional_str(s)


def _parse_replace_method(s: Optional[str]) -> Optional[str]:
    # allow disabling via "", "None", "null"
    return _parse_optional_str(s)


@torch.no_grad()
def main(args: argparse.Namespace) -> None:
    device = f"cuda:{args.cuda}" if args.cuda is not None else args.device
    attn_impl = _parse_attn_impl(args.attn_impl)
    rm = _parse_replace_method(args.replace_method)

    logging.info(f"Using device: {device}")
    logging.info(f"Loading model: {args.hf_path}")
    logging.info(f"attn_implementation={attn_impl!r}, dtype=bfloat16")

    model = AutoModelForCausalLM.from_pretrained(
        args.hf_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=attn_impl,
        trust_remote_code=True,
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(args.hf_path, trust_remote_code=True)
    if tokenizer.bos_token and not getattr(tokenizer, "add_bos_token", False) and hasattr(tokenizer, "add_bos_token"):
        tokenizer.add_bos_token = True
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # Step 2/3: replacement + inference conversion (match fake_int8_ppl.py)
    if rm is not None:
        logging.info(f"Replacing weights with {rm} (skip_lm_head={args.skip_lm_head})")
        replace_modules_for_qat(model, rm, skip_lm_head=args.skip_lm_head)
        convert_to_inference_mode(model)
        model.to(device)
    else:
        logging.info("replace_method disabled (no weight replacement)")

    # 修改思路（推理时验证替换是否真正生效）：
    # - 仅“看到替换日志”不够，必须确认 forward 真的走到了 TwoStage 层；
    # - 这里用 forward hook 做运行时探针：一旦命中就打印 [VERIFY]；
    # - 如果整个推理过程都没命中，就直接抛错，避免悄悄回落到旧实现。
    two_stage_probe = None
    two_stage_called = {"flag": False, "name": None, "cls": None}
    if rm == "complex_phase_v2_split_two_stage":
        two_stage_hits = []
        for n, m in model.named_modules():
            if isinstance(m, QATLinearComplexPhaseV2SplitTwoStage):
                two_stage_hits.append((n, m))
        if not two_stage_hits:
            raise RuntimeError(
                "replace_method=complex_phase_v2_split_two_stage but no QATLinearComplexPhaseV2SplitTwoStage found in model. "
                "This means the replacement did not take effect (or all eligible Linear layers were skipped)."
            )

        logging.info(f"[VERIFY] TwoStage modules found: {len(two_stage_hits)} (hooking the first one)")
        probe_name, probe_mod = two_stage_hits[0]

        def _pre_hook(mod, inputs):
            if not two_stage_called["flag"]:
                two_stage_called["flag"] = True
                two_stage_called["name"] = probe_name
                two_stage_called["cls"] = mod.__class__.__name__
                logging.info(
                    f"[VERIFY] TwoStage layer called in forward: name={probe_name!r} cls={mod.__class__.__name__} "
                    f"_quant_ready={getattr(mod, '_quant_ready', None)}"
                )

        probe_mod.register_forward_pre_hook(_pre_hook)

    # Step 4: apply fake-int8 patches (match fake_int8_ppl.py)
    n_layers = int(model.config.num_hidden_layers)
    layers = _parse_layers(args.layers, n_layers)
    logging.info(f"Patching layers count={len(layers)} group_size={args.group_size}")
    patch_attn(model, layers, args.group_size)
    patch_mlp(model, layers, args.group_size)

    # Sanity generation for human inspection (train/infer parity check)
    if args.gen_prompt is not None and str(args.gen_prompt).strip() != "":
        prompt = str(args.gen_prompt)
        logging.info(f"Generation sanity check prompt: {prompt!r}")
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        input_len = int(enc["input_ids"].shape[1])
        gen_kwargs = dict(
            **enc,
            max_new_tokens=int(args.gen_max_new_tokens),
            use_cache=bool(args.gen_use_cache),
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
        if args.gen_do_sample:
            gen_kwargs.update(dict(
                do_sample=True,
                temperature=float(args.gen_temperature),
                top_p=float(args.gen_top_p),
            ))
        else:
            gen_kwargs.update(dict(do_sample=False))

        out_ids = model.generate(**gen_kwargs)
        full_text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
        cont_ids = out_ids[0, input_len:]
        cont_text = tokenizer.decode(cont_ids, skip_special_tokens=True)
        print("\n=== GENERATION SANITY CHECK ===")
        print("PROMPT:")
        print(prompt)
        print("\nCONTINUATION:")
        print(cont_text)
        if args.gen_print_full:
            print("\nFULL:")
            print(full_text)
        print("=== END SANITY CHECK ===\n")

    if args.skip_tasks:
        if rm == "complex_phase_v2_split_two_stage" and not two_stage_called["flag"]:
            raise RuntimeError(
                "[VERIFY] TwoStage layer was NOT called during generation sanity check. "
                "This indicates inference did not hit your two-stage implementation."
            )
        logging.info("skip_tasks=True, exiting after generation sanity check")
        return

    task_names = [t.strip() for t in args.tasks.split(",") if t.strip()]
    logging.info(f"Evaluating tasks: {task_names}")

    lm_eval_model = LMEvalAdaptor(args.hf_path, model, tokenizer, args.batch_size, args.ctx_size, device=device)
    results = evaluator.simple_evaluate(
        model=lm_eval_model,
        tasks=task_names,
        batch_size=args.batch_size,
        no_cache=True,
        num_fewshot=args.num_fewshot,
    )

    print(evaluator.make_table(results))

    if rm == "complex_phase_v2_split_two_stage" and not two_stage_called["flag"]:
        raise RuntimeError(
            "[VERIFY] TwoStage layer was NOT called during lm-eval inference. "
            "This indicates inference did not hit your two-stage implementation."
        )

    if args.output_path:
        out_dir = os.path.dirname(args.output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        if isinstance(results, dict) and "config" in results and isinstance(results["config"], dict):
            results["config"]["model"] = args.hf_path
        with open(args.output_path, "w") as f:
            json.dump(results, f, indent=2)
        logging.info(f"Saved results to: {args.output_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hf_path", type=str, default=hf_path)
    ap.add_argument("--tasks", type=str, default=tasks)
    ap.add_argument("--batch_size", type=int, default=batch_size)
    ap.add_argument("--num_fewshot", type=int, default=num_fewshot)
    ap.add_argument("--ctx_size", type=int, default=ctx_size)
    ap.add_argument("--device", type=str, default=device)
    ap.add_argument("--cuda", type=int, default=None)

    # Align with fake_int8_ppl.py: default attn_impl is None
    ap.add_argument("--attn_impl", dest="attn_impl", type=str, default=attn_impl, help='e.g. "flash_attention_2" / "sdpa" / "eager" / None')

    # Our method knobs (default matches your requirement)
    ap.add_argument("--group_size", type=int, default=group_size)
    ap.add_argument("--layers", type=str, default=layers, help="comma separated layer indices; default patches all layers")
    ap.add_argument(
        "--replace_method",
        type=str,
        default=replace_method,
        help='Set to "" or "None" to disable. Default comes from Config block.',
    )
    skip_group = ap.add_mutually_exclusive_group()
    skip_group.add_argument("--skip_lm_head", dest="skip_lm_head", action="store_true", help="When replacing, skip lm_head")
    skip_group.add_argument("--no_skip_lm_head", dest="skip_lm_head", action="store_false", help="Do not skip lm_head")
    ap.set_defaults(skip_lm_head=skip_lm_head)

    ap.add_argument("--output_path", type=str, default=output_path)

    # Generation sanity check args
    ap.add_argument("--gen_prompt", type=str, default=gen_prompt, help="If set, generate once before lm-eval")
    ap.add_argument("--gen_max_new_tokens", type=int, default=gen_max_new_tokens)
    gen_sample_group = ap.add_mutually_exclusive_group()
    gen_sample_group.add_argument("--gen_do_sample", dest="gen_do_sample", action="store_true", help="Enable sampling")
    gen_sample_group.add_argument("--gen_no_sample", dest="gen_do_sample", action="store_false", help="Disable sampling (greedy)")
    ap.set_defaults(gen_do_sample=gen_do_sample)
    ap.add_argument("--gen_temperature", type=float, default=gen_temperature)
    ap.add_argument("--gen_top_p", type=float, default=gen_top_p)
    gen_cache_group = ap.add_mutually_exclusive_group()
    gen_cache_group.add_argument("--gen_use_cache", dest="gen_use_cache", action="store_true", help="Use kv-cache during generation")
    gen_cache_group.add_argument("--gen_no_cache", dest="gen_use_cache", action="store_false", help="Disable kv-cache during generation")
    # Default to no-cache because the fake-int8 attention patch may not fully match HF's KV-cache interface.
    ap.set_defaults(gen_use_cache=False)
    ap.add_argument("--gen_print_full", action="store_true", help="Also print the full prompt+continuation")

    ap.add_argument("--skip_tasks", action="store_true", help="Only run generation sanity check, then exit")

    args = ap.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.random.manual_seed(args.seed)
    torch.set_grad_enabled(False)
    main(args)

