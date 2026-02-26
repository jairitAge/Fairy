# verify_qat_fixed.py
# 运行: cd /home/Fairy && python verify_qat_fixed.py

import torch
import sys
sys.path.insert(0, '/home/Fairy')

from transformers import AutoModelForCausalLM, AutoTokenizer
from model_module.qat_modules import (
    QATLinearComplexPhaseV2SplitTwoStage,
    replace_modules_for_qat,
    convert_to_inference_mode,
)

model_path = "/home/model"
device = "cuda:0"
replace_method = "complex_phase_v2_split_two_stage"


def verify_structure(model):
    print("\n=== 1. 静态结构检查 ===")
    total_linear, qat_count, non_qat = 0, 0, []
    for name, module in model.named_modules():
        cls = module.__class__.__name__
        if "Linear" in cls:
            total_linear += 1
            if isinstance(module, QATLinearComplexPhaseV2SplitTwoStage):
                qat_count += 1
            else:
                non_qat.append(f"  {name}: {cls}")
    print(f"总 Linear 层数量 : {total_linear}")
    print(f"QAT 替换层数量   : {qat_count}")
    if non_qat:
        print(f"⚠️  未替换的层 ({len(non_qat)} 个):")
        for s in non_qat: print(s)
    else:
        print("✅ 全部 Linear 层已替换")

    qat_modules = [m for m in model.modules() if isinstance(m, QATLinearComplexPhaseV2SplitTwoStage)]
    m0 = qat_modules[0]
    print(f"\n替换前样例层状态: _quant_ready={m0._quant_ready}, W_re_c1存在={hasattr(m0, 'W_re_c1')}")
    return qat_modules


def verify_lazy_init(model, tokenizer):
    """
    核心验证：_prepare_codes 是懒初始化，第一次forward时触发。
    不需要任何手动初始化，直接跑generate即可。
    """
    print("\n=== 2. 懒初始化验证 (第一次forward自动触发_prepare_codes) ===")

    qat_modules = [m for m in model.modules() if isinstance(m, QATLinearComplexPhaseV2SplitTwoStage)]
    m0 = qat_modules[0]

    print(f"forward前: _quant_ready={m0._quant_ready}, W_re_c1存在={hasattr(m0, 'W_re_c1')}")

    inputs = tokenizer("Hello", return_tensors="pt").to(device)
    try:
        with torch.no_grad():
            out = model(**inputs)
        print(f"forward后: _quant_ready={m0._quant_ready}, W_re_c1存在={hasattr(m0, 'W_re_c1')}")
        print(f"✅ 第一次forward成功，logits shape: {out.logits.shape}")

        # 检查参数是否都被初始化了
        expected = ['W_re_c1','W_im_c1','U_re_c1','U_im_c1',
                    'W_re_c2','W_im_c2','U_re_c2','U_im_c2',
                    'W_re_s1','W_im_s1','U_re_s1','U_im_s1',
                    'W_re_s2','W_im_s2','U_re_s2','U_im_s2']
        missing = [a for a in expected if not hasattr(m0, a)]
        if missing:
            print(f"⚠️  仍有参数未初始化: {missing}")
        else:
            print(f"✅ 全部16个量化参数已初始化")
            # 打印部分参数shape确认
            print(f"   W_re_c1 shape: {m0.W_re_c1.shape}, dtype: {m0.W_re_c1.dtype}")
            print(f"   W_re_s1 shape: {m0.W_re_s1.shape}, dtype: {m0.W_re_s1.dtype}  (fp8模拟→fp16存储)")

    except Exception as e:
        print(f"❌ forward失败: {e}")
        import traceback; traceback.print_exc()


def verify_generate(model, tokenizer):
    print("\n=== 3. generate测试 (prefill + decode) ===")
    inputs = tokenizer("Hello world", return_tensors="pt").to(device)
    try:
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=5,
                                  use_cache=True, do_sample=False)
        decoded = tokenizer.decode(out[0], skip_special_tokens=True)
        print(f"✅ generate成功，输出: {decoded}")
    except Exception as e:
        print(f"❌ generate失败: {e}")
        import traceback; traceback.print_exc()


def verify_second_forward_uses_cache(model, tokenizer):
    """验证第二次forward直接用缓存，不重复计算"""
    print("\n=== 4. 缓存复用验证 ===")
    qat_modules = [m for m in model.modules() if isinstance(m, QATLinearComplexPhaseV2SplitTwoStage)]
    m0 = qat_modules[0]

    # 记录第一次的W_re_c1内存地址
    if not hasattr(m0, 'W_re_c1'):
        print("⚠️  跳过（需先运行verify_lazy_init）")
        return

    ptr_before = m0.W_re_c1.data_ptr()
    inputs = tokenizer("Test", return_tensors="pt").to(device)
    with torch.no_grad():
        model(**inputs)
    ptr_after = m0.W_re_c1.data_ptr()

    if ptr_before == ptr_after:
        print("✅ 第二次forward复用了缓存参数，未重新计算")
    else:
        print("⚠️  参数地址变化，可能被重新计算了")


if __name__ == "__main__":
    print(f"Loading model: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16,
        device_map=device, trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    replace_modules_for_qat(model, replace_method)
    convert_to_inference_mode(model)
    model.eval()

    verify_structure(model)
    verify_lazy_init(model, tokenizer)       # 第一次forward，触发懒初始化
    verify_second_forward_uses_cache(model, tokenizer)  # 验证缓存
    verify_generate(model, tokenizer)        # 完整generate