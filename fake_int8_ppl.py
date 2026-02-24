#!/usr/bin/env python
# coding: utf-8
"""
Quick PPL evaluator for fake-int8 path.
- Loads model
- Optional weight replacement (complex_phase_v2 / split / split_two_stage)
- Applies fake-int8 patches from kv_cache_int8_fake (attn + mlp)
- Computes PPL on wikitext2 (default) using eval_utils.get_test_dataset

Edit the config section below to change model path / device / method / dataset.
"""

import math
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
import os
# This file lives at repo root, so repo root == dirname(__file__).
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from eval.eval_utils import get_test_dataset
from kv_cache_int8_fake import patch_attn, patch_mlp
from model_module.qat_modules import (
    QATLinearComplexPhaseV2SplitTwoStage,
    replace_modules_for_qat,
    convert_to_inference_mode,
)


# ====== Config (modify as needed) ======
model_path = "/home/model/Fairy2i-W2"
device = "cuda:3"
seqlen = 2048
group_size = 32

# choose one of: None / "complex_phase_v2" / "complex_phase_v2_split" / "complex_phase_v2_split_two_stage"
replace_method = "complex_phase_v2_split_two_stage"
skip_lm_head = False

dataset_name = "wikitext2"  # or "c4"

# Generation sanity check (quick, before PPL)
gen_prompt = "Explain activation quantization and give two additional points:"
gen_max_new_tokens = 64
gen_do_sample = True
gen_temperature = 0.8
gen_top_p = 0.9
# NOTE: algorithm-side KV-cache interface is not guaranteed; default to no-cache here.
gen_use_cache = False
# =======================================


@torch.no_grad()
def main():
    print(f"Loading model: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=None,
        trust_remote_code=True,
    )
    
    #model.config._attn_implementation = "eager"
    #for layer in model.model.layers:
    #    if hasattr(layer.self_attn, "_attn_implementation"):
    #        layer.self_attn._attn_implementation = "eager"
                
    # optional weight replacement + inference conversion
    if replace_method:
        print(f"Replacing weights with {replace_method} (skip_lm_head={skip_lm_head})")
        replace_modules_for_qat(model, replace_method, skip_lm_head=skip_lm_head)
        convert_to_inference_mode(model)

        # 修改思路（推理时验证替换是否真正生效）：
        # - replace_modules_for_qat 只能保证“结构上替换过”，但不能保证推理路径一定会命中该层；
        # - 这里挂一个 forward hook：推理一旦真正跑到 TwoStage 层就打印 [VERIFY]；
        # - 如果 sanity generation 结束都没命中，就直接报错，避免误以为在跑新算法。
        if replace_method == "complex_phase_v2_split_two_stage":
            hits = [(n, m) for n, m in model.named_modules() if isinstance(m, QATLinearComplexPhaseV2SplitTwoStage)]
            if not hits:
                raise RuntimeError(
                    "replace_method=complex_phase_v2_split_two_stage but no QATLinearComplexPhaseV2SplitTwoStage found in model. "
                    "Replacement did not take effect (or all eligible Linear layers were skipped)."
                )
            print(f"[VERIFY] TwoStage modules found: {len(hits)} (hooking the first one)")
            called = {"flag": False}

            probe_name, probe_mod = hits[0]

            def _pre_hook(mod, inputs):
                if not called["flag"]:
                    called["flag"] = True
                    print(
                        f"[VERIFY] TwoStage layer called in forward: name={probe_name!r} cls={mod.__class__.__name__} "
                        f"_quant_ready={getattr(mod, '_quant_ready', None)}"
                    )

            probe_mod.register_forward_pre_hook(_pre_hook)

    # apply fake-int8 patches (all layers)
    num_layers = model.config.num_hidden_layers
    patch_attn(model, list(range(num_layers)), group_size)
    patch_mlp(model, list(range(num_layers)), group_size)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.bos_token and not getattr(tokenizer, "add_bos_token", False) and hasattr(tokenizer, "add_bos_token"):
        tokenizer.add_bos_token = True
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum").to(device)

    # Generation sanity check (print continuation only)
    if gen_prompt is not None and str(gen_prompt).strip() != "":
        prompt = str(gen_prompt)
        enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        enc = {k: v.to(device) for k, v in enc.items()}
        input_len = int(enc["input_ids"].shape[1])
        gen_kwargs = dict(
            **enc,
            max_new_tokens=int(gen_max_new_tokens),
            use_cache=bool(gen_use_cache),
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        )
        if gen_do_sample:
            gen_kwargs.update(
                dict(
                    do_sample=True,
                    temperature=float(gen_temperature),
                    top_p=float(gen_top_p),
                )
            )
        else:
            gen_kwargs.update(dict(do_sample=False))

        out_ids = model.generate(**gen_kwargs)
        cont_ids = out_ids[0, input_len:]
        cont_text = tokenizer.decode(cont_ids, skip_special_tokens=True)
        print("\n=== GENERATION SANITY CHECK (PPL) ===")
        print("PROMPT:")
        print(prompt)
        print("\nCONTINUATION:")
        print(cont_text)
        print("=== END SANITY CHECK ===\n")
        if replace_method == "complex_phase_v2_split_two_stage" and "called" in locals() and not called["flag"]:
            raise RuntimeError(
                "[VERIFY] TwoStage layer was NOT called during generation sanity check. "
                "This indicates inference did not hit your two-stage implementation."
            )

    print(f"Preparing dataset: {dataset_name}, seqlen={seqlen}")
    testdata = get_test_dataset(dataset_name, tokenizer, seqlen=seqlen)

    print("Evaluating PPL...")
    model.eval()
    acc_loss, count = 0.0, 0
    for ids in tqdm(testdata):
        inp = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
        with torch.no_grad():
            logits = model(inp).logits[:, :-1, :]
        labels = inp[:, 1:].clone()
        labels[inp[:, :-1] == tokenizer.eos_token_id] = -100
        loss = loss_fct(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
        acc_loss += loss.item()
        count += labels.numel() - (labels == -100).sum().item()

    avg_loss = acc_loss / count / math.log(2)
    ppl = 2 ** avg_loss
    print(f"Fake-int8 PPL ({dataset_name}): {ppl:.4f}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
