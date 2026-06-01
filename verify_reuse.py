#!/usr/bin/env python
# coding: utf-8
"""
验证 2-bit bit-plane reuse 算法正确性（对应 fake_int8_ppl.py 中 reuse_2bit_scheme=1/2 路径）：

实际 reuse 流程：
  (U_re_c1, U_im_c1) ternary {-1,0,1}
       ↓ encode_2bit(scheme=1): +re=0, -re=1, +im=2, -im=3
  code_2bit {0,1,2,3}
       ↓ 拆 bit plane
  bit0 = code & 1       → {0,1}
  bit1 = (code>>1) & 1  → {0,1}
       ↓ 对 bit0、bit1 各自做 {0,1} 上的 1-bit Hamming ≤ 1 reuse
  new_bit0, new_bit1    → {0,1}
       ↓ 拼回
  new_code = (new_bit1<<1) | new_bit0

本脚本对第 0 个 window 手动跑上述流程，打印 bit0/bit1 平面的 unit 并逐对验证。
"""

import sys, os
ROOT = os.path.abspath(os.path.dirname(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import torch
from transformers import AutoModelForCausalLM
from model_module.qat_modules import replace_modules_for_qat, QATLinearComplexPhaseV2SplitTwoStage

# ---- 配置 ----
model_path  = "/root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2"
device      = "cuda:0"
scheme      = 1          # 与 fake_int8_ppl.py 中 reuse_2bit_scheme 一致

window_rows = 8
window_cols = 256
unit_rows   = 8
unit_cols   = 1
# --------------


def encode_2bit(re_c: torch.Tensor, im_c: torch.Tensor, scheme: int) -> torch.Tensor:
    result = torch.zeros(re_c.shape, dtype=torch.int8)
    if scheme == 1:
        result[re_c > 0] = 0
        result[re_c < 0] = 1
        result[im_c > 0] = 2
        result[im_c < 0] = 3
    else:
        result[re_c > 0] = 0
        result[im_c > 0] = 1
        result[re_c < 0] = 3
        result[im_c < 0] = 2
    return result


def hamming(a: torch.Tensor, b: torch.Tensor) -> int:
    return int((a != b).sum().item())


def run_reuse_one_window_binary(bitplane: torch.Tensor):
    """
    对一个 {0,1} bit plane 矩阵的第 0 个 window 做 reuse。
    返回 (orig_units, after_units, unit_to_base)
    """
    n_ur = window_rows // unit_rows
    n_uc = window_cols // unit_cols
    n = n_ur * n_uc
    unit_len = unit_rows * unit_cols

    window = bitplane[:window_rows, :window_cols].clone()
    units_orig = (window
                  .reshape(n_ur, unit_rows, n_uc, unit_cols)
                  .permute(0, 2, 1, 3)
                  .contiguous()
                  .reshape(n, unit_len).clone())

    units_t = units_orig.clone()

    close = (units_t.unsqueeze(1) != units_t.unsqueeze(0)).sum(dim=2) <= 1
    close.fill_diagonal_(False)
    counts = close.sum(dim=1).float()

    assigned = torch.zeros(n, dtype=torch.bool)
    unit_to_base = [-1] * n

    while True:
        active_counts = counts.masked_fill(assigned, -1.0)
        if active_counts.max().item() <= 0:
            break
        best = int(active_counts.argmax().item())

        active = ~assigned
        direct_match = close[best] & active

        base_unit = units_t[best].clone()
        for j in range(n):
            if direct_match[j]:
                unit_to_base[j] = best
        units_t[direct_match] = base_unit

        newly_assigned = direct_match.clone()
        newly_assigned[best] = True
        counts -= close[:, newly_assigned].sum(dim=1).float()
        counts[newly_assigned] = -1.0
        assigned = assigned | newly_assigned

    return units_orig, units_t, unit_to_base


def verify_bitplane(name: str, bitplane: torch.Tensor):
    """对一个 {0,1} bit plane 跑验证并打印结果"""
    print(f"\n{'='*60}")
    print(f"  {name}  (值域: {bitplane.unique().tolist()})")
    print(f"{'='*60}")
    print(f"  shape={bitplane.shape},  1的比例={100*(bitplane==1).float().mean():.2f}%,  0的比例={100*(bitplane==0).float().mean():.2f}%")

    units_orig, units_after, unit_to_base = run_reuse_one_window_binary(bitplane)
    n = units_orig.shape[0]
    reused = [i for i in range(n) if unit_to_base[i] != -1]
    print(f"  window 内 {n} 个 units，被复用的有 {len(reused)} 个 ({100*len(reused)/n:.1f}%)")

    # 打印前 15 个被复用 unit
    print(f"\n  {'idx':>4}  {'base':>4}  {'HD':>3}  {'原始 unit (bit平面 {0,1})':50}  {'base unit':50}")
    print("  " + "-" * 115)
    for idx, i in enumerate(reused[:15]):
        b = unit_to_base[i]
        hd = hamming(units_orig[i], units_orig[b])
        print(f"  {i:>4}  {b:>4}  {hd:>3}  {str(units_orig[i].tolist()):50}  {str(units_orig[b].tolist()):50}")
    if len(reused) > 15:
        print(f"  ... (共 {len(reused)} 个，只显示前 15)")

    # 全量正确性：Hamming ≤ 1
    errors_hd = [(i, unit_to_base[i], hamming(units_orig[i], units_orig[unit_to_base[i]]))
                 for i in reused if hamming(units_orig[i], units_orig[unit_to_base[i]]) > 1]
    # 全量正确性：写入一致
    errors_eq = [i for i in reused if not (units_after[i] == units_after[unit_to_base[i]]).all()]

    if errors_hd:
        print(f"\n  ❌ Hamming > 1 的错误: {len(errors_hd)} 个")
        for i, b, hd in errors_hd[:5]:
            print(f"       unit {i} -> base {b}, hamming={hd}")
    else:
        print(f"\n  ✅ 全部 {len(reused)} 个被复用 unit 原始 Hamming ≤ 1，正确！")

    if errors_eq:
        print(f"  ❌ reuse 后与 base 不等: {len(errors_eq)} 个")
    else:
        print(f"  ✅ 全部被复用 unit reuse 后与 base 完全相等，写入正确！")

    # 打印 bit plane 前两行供肉眼观察
    print(f"\n  bit plane 第 0 行（前 64 列）: {bitplane[0, :64].tolist()}")
    print(f"  bit plane 第 1 行（前 64 列）: {bitplane[1, :64].tolist()}")


def main():
    print("Loading model ...")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=None,
        trust_remote_code=True,
    )
    replace_modules_for_qat(model, "complex_phase_v2_split_two_stage", skip_lm_head=False)

    mod = model.model.layers[0].self_attn.q_proj
    assert isinstance(mod, QATLinearComplexPhaseV2SplitTwoStage)
    mod._prepare_codes()

    re_c = mod.U_re_c1.cpu().to(torch.int8)
    im_c = mod.U_im_c1.cpu().to(torch.int8)

    print(f"\nU_re_c1 shape={re_c.shape}, unique={re_c.unique().tolist()}")
    print(f"U_im_c1 shape={im_c.shape}, unique={im_c.unique().tolist()}")
    # 稀疏性
    for name, mat in [("U_re_c1", re_c), ("U_im_c1", im_c)]:
        pct = 100.0 * (mat != 0).float().mean().item()
        print(f"  {name}: 非零比例 {pct:.2f}% (零占 {100-pct:.2f}%)")

    # --- Step 1: encode to 2-bit ---
    code_2bit = encode_2bit(re_c.float(), im_c.float(), scheme)
    print(f"\nencode_2bit(scheme={scheme}) → code_2bit unique={code_2bit.unique().tolist()}")
    print(f"  分布: " + ", ".join(
        f"{v}:{(code_2bit==v).sum().item()}" for v in [0, 1, 2, 3]))

    # --- Step 2: 拆 bit plane ---
    bit0 = (code_2bit & 1).to(torch.int8)
    bit1 = ((code_2bit >> 1) & 1).to(torch.int8)
    print(f"\nbit0 unique={bit0.unique().tolist()}  (值域应为 {{0,1}})")
    print(f"bit1 unique={bit1.unique().tolist()}  (值域应为 {{0,1}})")

    # --- Step 3: 对每个 bit plane 验证 reuse ---
    verify_bitplane("bit0 平面  (code & 1)", bit0)
    verify_bitplane("bit1 平面  ((code>>1) & 1)", bit1)


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
