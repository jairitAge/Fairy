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
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval.eval_utils import get_test_dataset
from kv_cache_int8_fake import patch_attn, patch_mlp
from model_module.qat_modules import replace_modules_for_qat, convert_to_inference_mode


# ====== Config (modify as needed) ======
model_path = "/root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2"
device = "cuda:0"
seqlen = 2048
group_size = 32

# choose one of: None / "complex_phase_v2" / "complex_phase_v2_split" / "complex_phase_v2_split_two_stage"
replace_method = "complex_phase_v2_split_two_stage"
skip_lm_head = False

dataset_name = "wikitext2"  # or "c4"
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

    # apply fake-int8 patches (all layers)
    num_layers = model.config.num_hidden_layers
    patch_attn(model, list(range(num_layers)), group_size)
    patch_mlp(model, list(range(num_layers)), group_size)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum").to(device)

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
