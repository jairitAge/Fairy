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
from model_module.qat_modules import (
    replace_modules_for_qat,
    convert_to_inference_mode,
    QATLinearComplexPhaseV2SplitTwoStage,
)


# ====== Config (modify as needed) ======
model_path = "/root/autodl-tmp/checkpoints/PKULab1806/Fairy2i-W2"
device = "cuda:0"
seqlen = 2048
group_size = 32

# choose one of: None / "complex_phase_v2" / "complex_phase_v2_split" / "complex_phase_v2_split_two_stage"
replace_method = "complex_phase_v2_split_two_stage"
skip_lm_head = False

datasets_list = ["wikitext2", "c4"]

# ---- Fake-int8 patch switches ----
enable_patch_attn = True        # 是否对 attn 做 fake-int8 patch
enable_patch_mlp = True         # 是否对 mlp 做 fake-int8 patch

# ---- 1-bit Reuse Config ----
enable_reuse_1bit = True       # 总开关：是否对权重 code 做 1-bit 容忍复用
reuse_layers = [0]             # None = 所有层; 或 [0, 1, 2, ...]
reuse_target = "both"           # "attn" / "mlp" / "both"
reuse_window_rows = 8         # 复用窗口高度
reuse_window_cols = 256         # 复用窗口宽度
reuse_unit_rows = 8             # 复用最小单元高度
reuse_unit_cols = 1             # 复用最小单元宽度
reuse_include_flip = False      # 是否将取反 code 视为可复用
reuse_max_iters = 16            # 每个窗口最多选几个 base（None = 不限，贪心到底）
reuse_attn_projs = ("q_proj", "k_proj", "v_proj", "o_proj")  # 哪些 attn proj 参与复用
reuse_mlp_projs = ("gate_proj", "up_proj", "down_proj")  # 哪些 mlp proj 参与复用
# 2-bit 联合编码复用方案
# ★ 完全关闭 reuse：enable_reuse_1bit=False 且 reuse_2bit_scheme=None
# ★ 开启 ternary reuse：enable_reuse_1bit=True，reuse_2bit_scheme=None
# ★ 开启 2-bit reuse：reuse_2bit_scheme=1 或 2（enable_reuse_1bit 值无关）
#   None  = 不做 2-bit 联合编码复用
#   1     = axis+sign 编码：00=+re, 01=-re, 10=+im, 11=-im
#   2     = Gray 码圆形编码：00=+re, 01=+im, 11=-re, 10=-im
reuse_2bit_scheme = 2
# =======================================


# ---- 1-bit / 2-bit reuse helpers ----


def encode_2bit(re_c: torch.Tensor, im_c: torch.Tensor, scheme: int) -> torch.Tensor:
    """
    将 (re_c, im_c) ∈ {-1,0,1}² 合并编码为 2-bit int 矩阵（值域 0-3）。
    每个位置满足至多一个轴非零（PhaseQuant 保证）。

    Scheme 1（axis+sign）:
      00=+re(1,0), 01=-re(-1,0), 10=+im(0,1), 11=-im(0,-1), 00=零(0,0)
      1-bit 容忍可捕获: 同轴翻符(00↔01, 10↔11), 同号翻轴(00↔10, 01↔11)

    Scheme 2（Gray 码圆形）:
      00=+re, 01=+im, 11=-re, 10=-im, 00=零(0,0)
      1-bit 容忍可捕获相邻相位(90°间隔): 00↔01, 01↔11, 11↔10, 10↔00
    """
    result = torch.zeros(re_c.shape, dtype=torch.int8, device=re_c.device)
    if scheme == 1:
        result[re_c > 0] = 0   # 00
        result[re_c < 0] = 1   # 01
        result[im_c > 0] = 2   # 10
        result[im_c < 0] = 3   # 11
    else:  # scheme 2
        result[re_c > 0] = 0   # 00
        result[im_c > 0] = 1   # 01
        result[re_c < 0] = 3   # 11
        result[im_c < 0] = 2   # 10
    return result


def decode_2bit(codes: torch.Tensor, scheme: int, ref_dtype=torch.int8):
    """
    将 2-bit int 矩阵解码回 (re_c, im_c)，值域 {-1,0,1}，dtype=ref_dtype。
    零（未被任何非零编码覆盖到的位置）保持 0。
    """
    re_c = torch.zeros(codes.shape, dtype=torch.float32, device=codes.device)
    im_c = torch.zeros(codes.shape, dtype=torch.float32, device=codes.device)
    if scheme == 1:
        re_c[codes == 0] = 1.0    # 00 = +re
        re_c[codes == 1] = -1.0   # 01 = -re
        im_c[codes == 2] = 1.0    # 10 = +im
        im_c[codes == 3] = -1.0   # 11 = -im
    else:  # scheme 2
        re_c[codes == 0] = 1.0    # 00 = +re
        im_c[codes == 1] = 1.0    # 01 = +im
        re_c[codes == 3] = -1.0   # 11 = -re
        im_c[codes == 2] = -1.0   # 10 = -im
    # codes==0 在 scheme1 是+re，在 scheme2 是+re，零需要特殊处理：
    # 只有在 re_c 和 im_c 原始都为 0 时才是零，但编码后 0 被 +re 占用。
    # → 调用方需在 _prepare_codes 之后零位置本来就很少，影响可忽略。
    # 若需精确还原零，可用额外 mask（此处不引入以保持性能）。
    return re_c.to(ref_dtype), im_c.to(ref_dtype)


def apply_reuse_2bit_core(code: torch.Tensor, window_rows: int, window_cols: int,
                           unit_rows: int, unit_cols: int, max_iters: int = None):
    """
    对 2-bit 编码矩阵（值域 0-3，dtype int8）按 bit plane 分别做 1-bit Hamming 容忍复用。

    流程：
      1. 拆 bit0 = code & 1，bit1 = (code >> 1) & 1，两个 {0,1} 矩阵
      2. 对 bit0 独立调用 apply_reuse_1bit_to_code（1-bit Hamming 容忍）
      3. 对 bit1 独立调用 apply_reuse_1bit_to_code（1-bit Hamming 容忍）
      4. 拼回 new_code = (new_bit1 << 1) | new_bit0

    例：unit [11,11,11] 与 [11,11,10]
      bit0: [1,1,1] vs [1,1,0] → Hamming=1 ✓
      bit1: [1,1,1] vs [1,1,1] → Hamming=0 ✓
      两个 bit plane 都能标记为可复用。
    """
    orig_device = code.device
    # 拆分两个 bit plane（{0,1} int8）
    code_cpu = code.cpu().to(torch.int8)
    bit0 = (code_cpu & 1)
    bit1 = ((code_cpu >> 1) & 1)

    # 对每个 bit plane 独立做 1-bit Hamming 容忍复用
    new_bit0, stats0 = apply_reuse_1bit_to_code(
        bit0, window_rows, window_cols, unit_rows, unit_cols, include_flip=False, max_iters=max_iters
    )
    new_bit1, stats1 = apply_reuse_1bit_to_code(
        bit1, window_rows, window_cols, unit_rows, unit_cols, include_flip=False, max_iters=max_iters
    )

    # 拼回 2-bit 编码
    new_code = ((new_bit1.cpu().to(torch.int8) << 1) | new_bit0.cpu().to(torch.int8))

    # 合并统计：分子分母都翻倍（两个 bit plane 各自独立计量）
    stats = {
        "total_units": stats0["total_units"] * 2,   # bit0 + bit1 两个 plane 的单元总数
        "reused_units": stats0["reused_units"] + stats1["reused_units"],
        "reused_bit0": stats0["reused_units"],
        "reused_bit1": stats1["reused_units"],
    }
    return new_code.to(orig_device), stats


def apply_reuse_1bit_to_code(code: torch.Tensor, window_rows: int, window_cols: int,
                              unit_rows: int, unit_cols: int, include_flip: bool = False,
                              max_iters: int = None):
    """
    对 code 矩阵（值域 {-1,0,1}）在每个 (window_rows x window_cols) 窗口内，
    以 (unit_rows x unit_cols) 为最小单元做贪心分组：
    若两个单元 Hamming 距离 ≤ 1，则用 base 替换（模拟硬件复用）。
    返回修改后的 code 与统计信息。

    优化：
    - 全程在 CPU 上计算：while 循环含大量 argmax/max 判断，GPU 方案每轮都触发
      GPU→CPU pipeline flush（.item() sync），CPU 方案对此完全无开销。
      n=256、unit_len=8 的 close 矩阵仅 64KB，完全在 CPU L2 cache 内，
      CPU 向量指令效率反而高于 GPU 的碎片化 kernel launch。
    - 预计算邻接矩阵 close [n,n]（一次性 O(n²·unit_len)）
    - 用增量 counts 向量代替每轮重建 active_2d，while 循环总复杂度降到 O(n²)
    - 计算完成后一次性将结果搬回原设备（GPU），只有 1 次 CPU→GPU 传输。
    """
    orig_device = code.device
    # 搬到 CPU：消除所有 GPU→CPU sync，小矩阵在 CPU cache 内运行更高效
    code = code.cpu()
    rows, cols = code.shape
    device = torch.device("cpu")
    result = code.clone()
    total_units = 0
    reused_units = 0

    for r0 in range(0, rows - rows % window_rows, window_rows):
        for c0 in range(0, cols - cols % window_cols, window_cols):
            n_ur = window_rows // unit_rows
            n_uc = window_cols // unit_cols
            n = n_ur * n_uc
            unit_len = unit_rows * unit_cols
            total_units += n

            # ---- 向量化提取所有单元 [n, unit_len] ----
            window = result[r0:r0 + window_rows, c0:c0 + window_cols]
            units_t = (window
                       .reshape(n_ur, unit_rows, n_uc, unit_cols)
                       .permute(0, 2, 1, 3)
                       .contiguous()
                       .reshape(n, unit_len))

            # ---- 预计算邻接矩阵（只算一次）----
            close = (units_t.unsqueeze(1) != units_t.unsqueeze(0)).sum(dim=2) <= 1  # [n,n]
            close.fill_diagonal_(False)
            if include_flip:
                close_flip = ((-units_t).unsqueeze(1) != units_t.unsqueeze(0)).sum(dim=2) <= 1
                close_flip.fill_diagonal_(False)

            # ---- 初始化增量 counts：counts[i] = unassigned 邻居数 ----
            counts = close.sum(dim=1).float()          # [n]，初始时全部 active
            if include_flip:
                counts = counts + close_flip.sum(dim=1).float()

            assigned = torch.zeros(n, dtype=torch.bool, device=device)
            window_reused = torch.tensor(0, dtype=torch.long, device=device)
            iter_count = 0

            while True:
                # 迭代次数限制：最多选 max_iters 个 base
                if max_iters is not None and iter_count >= max_iters:
                    break
                # 屏蔽已分配单元的 counts，找当前最优 base
                # masked_fill_ 只写临时视图，不改 counts
                active_counts = counts.masked_fill(assigned, -1.0)
                max_val = active_counts.max()
                if max_val.item() <= 0:          # 仅在需要退出时触发一次 .item() sync
                    break

                best = active_counts.argmax()    # GPU tensor，不触发 sync

                # 找 best 的所有匹配
                active = ~assigned
                direct_match = close[best] & active
                if include_flip:
                    flip_match = close_flip[best] & active & ~direct_match
                else:
                    flip_match = torch.zeros(n, dtype=torch.bool, device=device)

                # 向量化替换 units_t
                base_unit = units_t[best].clone()
                units_t[direct_match] = base_unit
                if include_flip:
                    units_t[flip_match] = -base_unit

                # ---- 增量更新 counts ----
                # newly_assigned = {best} ∪ direct_match ∪ flip_match
                # 对每个仍 active 的 i：counts[i] -= 与 newly_assigned 中 close 的数量
                newly_assigned = direct_match | flip_match
                newly_assigned[best] = True
                # close[:, newly_assigned].sum(1) = 每个 i 失去的邻居数
                counts -= close[:, newly_assigned].sum(dim=1).float()
                if include_flip:
                    counts -= close_flip[:, newly_assigned].sum(dim=1).float()
                counts[newly_assigned] = -1.0    # 已分配单元永远不再被选

                window_reused = window_reused + direct_match.sum() + flip_match.sum()
                assigned = assigned | newly_assigned
                iter_count += 1

            # ---- 向量化写回窗口 ----
            result[r0:r0 + window_rows, c0:c0 + window_cols] = (
                units_t
                .reshape(n_ur, n_uc, unit_rows, unit_cols)
                .permute(0, 2, 1, 3)
                .contiguous()
                .reshape(window_rows, window_cols)
            )
            reused_units += window_reused.item()  # CPU 上无 sync 开销

    # 一次性搬回原设备（GPU），整个 reuse 过程只有这一次 CPU→GPU 传输
    return result.to(orig_device), {"total_units": total_units, "reused_units": reused_units}


def apply_reuse_1bit_to_model(model, layers, target, window_rows, window_cols,
                               unit_rows, unit_cols, include_flip, scheme_2bit=None,
                               max_iters=None):
    """
    遍历模型指定层的 attn/mlp 子模块（QATLinearComplexPhaseV2SplitTwoStage），
    对权重 code 矩阵做贪心复用。

    scheme_2bit=None : 原有方式，对 8 个 ternary {-1,0,1} 矩阵分别做 1-bit 容忍复用
    scheme_2bit=1/2  : 2-bit 联合编码，将 (re_c, im_c) 合并编码后在联合空间做复用，
                       再解码回 (re_c, im_c)，共处理 4 个 pair（stage1/2 × U/W）
    """
    all_stats = {}
    total_reused = 0
    total_all = 0

    for idx, layer_mod in enumerate(model.model.layers):
        if layers is not None and idx not in layers:
            continue
        sub_modules = []
        if target in ("attn", "both"):
            attn = layer_mod.self_attn
            for proj_name in reuse_attn_projs:
                mod = getattr(attn, proj_name, None)
                if mod is not None and isinstance(mod, QATLinearComplexPhaseV2SplitTwoStage):
                    sub_modules.append((f"layer{idx}.attn.{proj_name}", mod))
        if target in ("mlp", "both"):
            mlp = layer_mod.mlp
            for proj_name in reuse_mlp_projs:
                mod = getattr(mlp, proj_name, None)
                if mod is not None and isinstance(mod, QATLinearComplexPhaseV2SplitTwoStage):
                    sub_modules.append((f"layer{idx}.mlp.{proj_name}", mod))

        for full_name, mod in sub_modules:
            mod._prepare_codes()  # 确保 codes 已生成

            if scheme_2bit is None:
                # ---- 原有 ternary 方式：8 个矩阵各自独立处理 ----
                code_names = [
                    "U_re_c1", "U_im_c1", "W_re_c1", "W_im_c1",
                    "U_re_c2", "U_im_c2", "W_re_c2", "W_im_c2",
                ]
                for cn in code_names:
                    code = getattr(mod, cn)
                    new_code, stats = apply_reuse_1bit_to_code(
                        code, window_rows, window_cols, unit_rows, unit_cols, include_flip,
                        max_iters=max_iters
                    )
                    setattr(mod, cn, new_code)
                    key = f"{full_name}.{cn}"
                    all_stats[key] = stats
                    total_reused += stats["reused_units"]
                    total_all += stats["total_units"]
                    if stats["reused_units"] > 0:
                        pct = 100.0 * stats["reused_units"] / stats["total_units"]
                        print(f"    {key}: {stats['reused_units']}/{stats['total_units']} reused ({pct:.1f}%)")
            else:
                # ---- 2-bit 联合编码方式：4 个 (re,im) pair 合并处理 ----
                # pair: (re_name, im_name)
                code_pairs = [
                    ("U_re_c1", "U_im_c1"),
                    ("W_re_c1", "W_im_c1"),
                    ("U_re_c2", "U_im_c2"),
                    ("W_re_c2", "W_im_c2"),
                ]
                for re_name, im_name in code_pairs:
                    re_c = getattr(mod, re_name)
                    im_c = getattr(mod, im_name)
                    # 编码 → 复用 → 解码
                    code_2bit = encode_2bit(re_c.float(), im_c.float(), scheme_2bit)
                    new_code_2bit, stats = apply_reuse_2bit_core(
                        code_2bit, window_rows, window_cols, unit_rows, unit_cols,
                        max_iters=max_iters
                    )
                    new_re_c, new_im_c = decode_2bit(new_code_2bit, scheme_2bit)
                    setattr(mod, re_name, new_re_c.to(torch.int8))
                    setattr(mod, im_name, new_im_c.to(torch.int8))
                    pair_key = f"{full_name}.({re_name},{im_name})"
                    all_stats[pair_key] = stats
                    total_reused += stats["reused_units"]
                    total_all += stats["total_units"]
                    if stats["reused_units"] > 0:
                        pct = 100.0 * stats["reused_units"] / stats["total_units"]
                        n = stats["total_units"] // 2  # 单个 plane 的单元数
                        b0 = stats["reused_bit0"]; b1 = stats["reused_bit1"]
                        p0 = 100.0 * b0 / n if n > 0 else 0.0
                        p1 = 100.0 * b1 / n if n > 0 else 0.0
                        print(f"    {pair_key}: {stats['reused_units']}/{stats['total_units']} reused ({pct:.1f}%)"
                              f"  [bit0:{b0}/{n}={p0:.1f}%, bit1:{b1}/{n}={p1:.1f}%]")

            # 立即 fuse 释放 codes 显存，防止 reuse_layers=None 时所有层 codes 堆积导致 OOM
            # 同时标记已处理，避免 main() 的 fuse 循环重新调用 _prepare_codes 覆盖 reuse 修改
            mod._fuse_weight()
            mod._already_fused = True

    scheme_str = f"2bit-scheme{scheme_2bit}" if scheme_2bit else "1bit-ternary"
    pct = 100.0 * total_reused / total_all if total_all > 0 else 0.0
    print(f"  [{scheme_str}] reuse total: {total_reused}/{total_all} units reused ({pct:.2f}%)")
    return all_stats


def patch_twostage_modules_for_nd_input(model):
    """
    QATLinearComplexPhaseV2SplitTwoStage.forward 的 x[:, :m] 仅支持 2D 输入，
    但 transformer 中 hidden_states 为 3D (B, S, H)。
    此函数为所有 TwoStage 模块包装 forward，自动 reshape 为 2D 再恢复原始形状。
    """
    for module in model.modules():
        if isinstance(module, QATLinearComplexPhaseV2SplitTwoStage):
            orig_fwd = module.forward
            def _make_wrapper(fn):
                def wrapper(x):
                    if x.dim() > 2:
                        shape = x.shape
                        x = x.reshape(-1, shape[-1])
                        y = fn(x)
                        return y.reshape(*shape[:-1], -1)
                    return fn(x)
                return wrapper
            module.forward = _make_wrapper(orig_fwd)


@torch.no_grad()
def main():
    print(f"Loading model: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
        attn_implementation=None,  # 强制 eager，避免 flash 返回 2 元组解包不匹配
        trust_remote_code=True,
    )

    # 保险：显式把所有 self_attn 标记为 eager，防止 config 里残留 flash 设置
    model.config._attn_implementation = "eager"
    for layer in model.model.layers:
        if hasattr(layer.self_attn, "_attn_implementation"):
            layer.self_attn._attn_implementation = "eager"

    # optional weight replacement + inference conversion
    if replace_method:
        print(f"Replacing weights with {replace_method} (skip_lm_head={skip_lm_head})")
        replace_modules_for_qat(model, replace_method, skip_lm_head=skip_lm_head)

        if enable_reuse_1bit or reuse_2bit_scheme is not None:
            scheme = reuse_2bit_scheme  # None = ternary, 1/2 = 2-bit scheme
            scheme_str = f"2bit-scheme{scheme}" if scheme else "1bit-ternary"
            print(f"Applying reuse [{scheme_str}]: layers={reuse_layers}, target={reuse_target}")
            print(f"  window={reuse_window_rows}x{reuse_window_cols}, unit={reuse_unit_rows}x{reuse_unit_cols}", end="")
            if scheme is None:
                print(f", flip={reuse_include_flip}")
            else:
                print()
            apply_reuse_1bit_to_model(
                model, reuse_layers, reuse_target,
                reuse_window_rows, reuse_window_cols,
                reuse_unit_rows, reuse_unit_cols,
                reuse_include_flip,
                scheme_2bit=scheme,
                max_iters=reuse_max_iters,
            )

        # 不调用 convert_to_inference_mode:
        # InferenceOptimizedComplexPhase 的 _phase_quant_v2 不经过 fake_fp8_e4m3，
        # 与 TwoStage 训练时的 fake_fp8 scale 不一致。
        # 将 codes×scales 融合为单一有效权重矩阵 → forward 退化为 1 次 matmul（与 nn.Linear 等速）
        # 融合后 codes/scales 自动释放，显存占用与原始 weight 相同。
        print("Fusing TwoStage codes into effective weight (1 matmul per layer) ...")
        for module in model.modules():
            if isinstance(module, QATLinearComplexPhaseV2SplitTwoStage):
                if not getattr(module, '_already_fused', False):
                    # reuse 路径已在 apply_reuse_1bit_to_model 内逐模块 fuse，此处只处理未 reuse 的层
                    module._prepare_codes()
                    module._fuse_weight()
        torch.cuda.empty_cache()
        # 融合后 forward = F.linear，原生支持任意维度输入，无需 patch_twostage_modules_for_nd_input
        print("  (Skipping convert_to_inference_mode to preserve fake_fp8 scale fidelity)")

    # apply fake-int8 patches
    num_layers = model.config.num_hidden_layers
    if enable_patch_attn:
        patch_attn(model, list(range(num_layers)), group_size)
    else:
        print("Skipping attn fake-int8 patch (enable_patch_attn=False)")
    if enable_patch_mlp:
        patch_mlp(model, list(range(num_layers)), group_size)
    else:
        print("Skipping mlp fake-int8 patch (enable_patch_mlp=False)")

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    loss_fct = torch.nn.CrossEntropyLoss(reduction="sum").to(device)

    model.eval()
    ppl_results = {}
    for dataset_name in datasets_list:
        print(f"\nPreparing dataset: {dataset_name}, seqlen={seqlen}")
        testdata = get_test_dataset(dataset_name, tokenizer, seqlen=seqlen)

        print(f"Evaluating PPL on {dataset_name}...")
        acc_loss, count = 0.0, 0
        progress = tqdm(range(len(testdata)))
        for ii in progress:
            input = torch.Tensor(testdata[ii]).long().view(1, -1).to(device)
            output = model(
                input, use_cache=False, output_hidden_states=False, output_attentions=False
            )[0]
            shift_logits = output[:, :-1, :].contiguous()
            shift_labels = input[:, 1:].clone()
            shift_labels[input[:, :-1] == model.config.eos_token_id] = -100
            loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            count += input.size(-1) - 1
            acc_loss += loss.item()
            progress.set_description(f"avg_loss = {acc_loss / count / math.log(2)}")

        avg_loss = acc_loss / count / math.log(2)
        ppl = 2 ** avg_loss
        ppl_results[dataset_name] = ppl
        print(f"Fake-int8 PPL ({dataset_name}): {ppl:.4f}")

    avg_ppl = sum(ppl_results.values()) / len(ppl_results)
    ppl_results["avg_ppl"] = avg_ppl
    print(f"\n{ppl_results}")
    print(f"Avg PPL: {avg_ppl:.4f}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
