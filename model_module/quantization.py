import torch
import torch.nn as nn
import math

@torch.no_grad()
def quantize_complex_tensor(w_real: torch.Tensor, w_imag: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply PhaseQuant logic to complex weight tensors"""
    phase = torch.angle(w_real + 1j * w_imag)

    real_pos = (phase >= -math.pi / 4) & (phase < math.pi / 4)
    real_neg = (phase >= 3 * math.pi / 4) | (phase < -3 * math.pi / 4)
    imag_pos = (phase >= math.pi / 4) & (phase < 3 * math.pi / 4)
    imag_neg = (phase >= -3 * math.pi / 4) & (phase < -math.pi / 4)

    mask_real = real_pos | real_neg
    mask_imag = imag_pos | imag_neg

    s_re = w_real[mask_real].abs().mean() if mask_real.any() else torch.tensor(0.0, device=w_real.device)
    s_im = w_imag[mask_imag].abs().mean() if mask_imag.any() else torch.tensor(0.0, device=w_imag.device)
    
    s_re = torch.clamp(s_re, min=1e-6)
    s_im = torch.clamp(s_im, min=1e-6)
    if torch.isnan(s_re) or torch.isinf(s_re): s_re = torch.tensor(1e-6, device=w_real.device)
    if torch.isnan(s_im) or torch.isinf(s_im): s_im = torch.tensor(1e-6, device=w_imag.device)

    qw_real = torch.zeros_like(w_real)
    qw_imag = torch.zeros_like(w_imag)
    
    qw_real[real_pos] = 1.0
    qw_real[real_neg] = -1.0
    qw_imag[imag_pos] = 1.0
    qw_imag[imag_neg] = -1.0

    qw_real_scaled = qw_real * s_re
    qw_imag_scaled = qw_imag * s_im
    return qw_real_scaled.to(w_real.dtype), qw_imag_scaled.to(w_imag.dtype)


@torch.no_grad()
def fake_fp8_e4m3(x: torch.Tensor):
    """
    将输入模拟量化到 fp8 e4m3 网格，然后返回 fp16 存储。
    近似规则：
    - 最大正常数约 448，最小正常数 2^-6 = 0.015625；更小视为 0（不处理次正规）。
    - mantissa 3 bits：对 1.x 的小数部分量化到 1/8 精度。
    结果用于“假 fp8” scale 存储，后续计算仍在 fp16/bf16。
    """
    max_val = torch.tensor(448.0, device=x.device, dtype=x.dtype)   # 最大有限值
    min_norm = torch.tensor(2.0 ** -6, device=x.device, dtype=x.dtype)  # 最小正规数
    min_sub = torch.tensor(2.0 ** -9, device=x.device, dtype=x.dtype)   # 最小次正规数

    a = x.abs()
    sign = torch.sign(x)

    a = torch.clamp(a, max=max_val)
    is_sub = a < min_norm

    # exponent（允许覆盖到 448，对应有效指数可到 8）
    a_safe = torch.where(a == 0, torch.ones_like(a), a)  # 避免 log2(0)
    exp = torch.floor(torch.log2(a_safe))
    exp = torch.clamp(exp, min=-6.0, max=8.0)
    # mantissa in [0,1)
    mant = a / torch.pow(2.0, exp) - 1.0
    quant_mant = torch.round(mant * 8.0) / 8.0  # 3 bits
    # 处理进位导致 mant=1.0 的情况
    carry = quant_mant >= 1.0
    exp = torch.where(carry, exp + 1.0, exp)
    quant_mant = torch.where(carry, torch.zeros_like(quant_mant), quant_mant)
    exp = torch.clamp(exp, max=8.0)

    recon = (1.0 + quant_mant) * torch.pow(2.0, exp)

    # 次正规数：简单按最小步长 2^-9 量化
    sub_recon = torch.round(a / min_sub) * min_sub
    recon = torch.where(is_sub, sub_recon, recon)
    recon = torch.clamp(recon, max=max_val)

    out = sign * recon
    return out.half()


@torch.no_grad()
def fake_fp8_e4m3_rescaled(x: torch.Tensor, target_amax: float = 128.0, eps: float = 1e-12):
    """
    假 FP8(E4M3) 量化，增加“缩放因子”以避免小幅值落入次正规/0 区域。

    原理：按张量级 amax 计算放大倍率 mult = target_amax / (amax+eps)，
    先将数值放大再做 fake_fp8_e4m3 量化，最后按 1/mult 拉回。

    说明：
    - target_amax 可设在 64~240 之间（默认为 128），把最大值压到 FP8 的舒适区。
    - 返回的值仍是 fp16/bf16 存储，不额外返回 mult，便于直接替换原函数用法。
    """
    amax = x.abs().amax()
    mult = target_amax / (amax + eps)
    x_scaled = x * mult
    x_q = fake_fp8_e4m3(x_scaled)
    x_deq = x_q / mult
    return x_deq


@torch.no_grad()
def fake_fp8_e4m3_rescaled_safe(
    x: torch.Tensor,
    target_amax: float = 128.0,
    max_mult: float = 16.0,
    eps: float = 1e-12,
):
    """
    更稳健的“放缩 + 假 FP8(E4M3)”：
    - 仅在 amax 小于 target_amax 时放大，避免对本就较大的张量进行压缩。
    - 放大倍率 mult 还会被限制在 [1, max_mult]，防止小幅值被极端放大。

    参数：
      target_amax: 希望把张量最大值推到的目标幅度（经验值可 64~128）。
      max_mult: 放大倍率上限（默认 16），控制过度放大。
      eps: 数值稳定项。
    返回：
      量化-反量化后的张量（fp16/bf16），可直接替换原 fake_fp8_e4m3 的用法。
    """
    amax = x.abs().amax()
    # 仅放大，不压缩；并限制最大放大倍率
    need_up = amax < target_amax
    mult = torch.where(need_up, target_amax / (amax + eps), torch.ones_like(amax))
    mult = torch.clamp(mult, 1.0, max_mult)

    x_scaled = x * mult
    x_q = fake_fp8_e4m3(x_scaled)
    x_deq = x_q / mult
    return x_deq


@torch.no_grad()
def fake_fp8_e4m3_twolevel(
    x: torch.Tensor,
    target_amax: float = 128.0,
    max_mult: float = 16.0,
    min_mult: float = 1.0,
    eps: float = 1e-12,
):
    """
    更接近两级缩放思路的假 FP8(E4M3)：
    - 仅当 amax < target_amax 时放大；不做压缩。
    - 放大倍率 mult 被限制在 [min_mult, max_mult]，默认只放大、不缩小。
    - 先放大 -> 假 fp8 -> 再除回 mult。
    用途：激活/scale 量化时，避免小幅值落在 E4M3 的次正规/0 区域，同时不极端放大。
    """
    amax = x.abs().amax()
    need_up = amax < target_amax
    mult = torch.where(need_up, target_amax / (amax + eps), torch.ones_like(amax))
    mult = torch.clamp(mult, min_mult, max_mult)

    x_scaled = x * mult
    x_q = fake_fp8_e4m3(x_scaled)
    x_deq = x_q / mult
    return x_deq


@torch.no_grad()
def fake_fp8_e4m3_grid(x: torch.Tensor, rounding: str = "nearest") -> torch.Tensor:
    """
    直接按 E4M3 网格取整的单级假量化（不含放缩）。
    - 指数 4bits, mantissa 3bits, bias=7，最大值 448。
    - rounding: 'nearest' 或 'ceil'。
    """
    max_val = 448.0
    n_mantissa_bits = 3
    bias = 7
    max_exp = 8.0          # 最大有效指数
    min_exp = 1.0 - bias   # -6

    sign = torch.sign(x)
    vals = torch.abs(x).clamp(min=1e-32)

    log2_vals = torch.floor(torch.log2(vals))
    exp = torch.clamp(log2_vals, min=min_exp, max=max_exp)
    step = torch.pow(2.0, exp - n_mantissa_bits)

    if rounding == "nearest":
        q = torch.round(vals / step) * step
    elif rounding == "ceil":
        q = torch.ceil(vals / step) * step
    else:
        raise ValueError("rounding must be 'nearest' or 'ceil'")

    q = torch.clamp(q, max=max_val)
    return (q * sign).to(x.dtype)


@torch.no_grad()
def fake_fp8_e4m3_twolevel_grid(
    x: torch.Tensor,
    target_amax: float = 128.0,
    min_mult: float = 0.25,
    max_mult: float = 16.0,
    rounding: str = "nearest",
    eps: float = 1e-12,
):
    """
    两级：外层放缩 + E4M3 网格取整。
    - 外层仅在 amax<target_amax 时放大；同时 mult 限制在 [min_mult, max_mult]。
    - 内层用 fake_fp8_e4m3_grid 做网格量化。
    """
    amax = x.abs().amax()
    need_up = amax < target_amax
    mult = torch.where(need_up, target_amax / (amax + eps), torch.ones_like(amax))
    mult = torch.clamp(mult, min_mult, max_mult)

    x_scaled = x * mult
    x_q = fake_fp8_e4m3_grid(x_scaled, rounding=rounding)
    x_deq = x_q / mult
    return x_deq


@torch.no_grad()
def quantize_complex_tensor_code(w_real: torch.Tensor, w_imag: torch.Tensor):
    """
    PhaseQuant V1：返回符号码 {-1,0,1} 与对应 scale（标量），便于拆分存储。
    """
    phase = torch.angle(w_real + 1j * w_imag)

    real_pos = (phase >= -math.pi / 4) & (phase < math.pi / 4)
    real_neg = (phase >= 3 * math.pi / 4) | (phase < -3 * math.pi / 4)
    imag_pos = (phase >= math.pi / 4) & (phase < 3 * math.pi / 4)
    imag_neg = (phase >= -3 * math.pi / 4) & (phase < -math.pi / 4)

    mask_real = real_pos | real_neg
    mask_imag = imag_pos | imag_neg

    s_re = w_real[mask_real].abs().mean() if mask_real.any() else torch.tensor(0.0, device=w_real.device)
    s_im = w_imag[mask_imag].abs().mean() if mask_imag.any() else torch.tensor(0.0, device=w_imag.device)
    s_re = torch.clamp(s_re, min=1e-6)
    s_im = torch.clamp(s_im, min=1e-6)
    if torch.isnan(s_re) or torch.isinf(s_re): s_re = torch.tensor(1e-6, device=w_real.device)
    if torch.isnan(s_im) or torch.isinf(s_im): s_im = torch.tensor(1e-6, device=w_imag.device)

    qw_real = torch.zeros_like(w_real)
    qw_imag = torch.zeros_like(w_imag)
    qw_real[real_pos] = 1.0
    qw_real[real_neg] = -1.0
    qw_imag[imag_pos] = 1.0
    qw_imag[imag_neg] = -1.0

    return qw_real, qw_imag, s_re, s_im

def apply_complex_inspired_quantization(model: nn.Module):
    """Apply complex-inspired quantization to real-valued model"""
    print("Applying complex-inspired quantization (PhaseQuant-based)...")
    
    @torch.no_grad()
    def quantize_linear_layer(module: nn.Linear):
        A = module.weight.data
        if A.shape[0] % 2 != 0 or A.shape[1] % 2 != 0:
            print(f"  -> Skipping layer (non-even dimensions): {A.shape}")
            return

        n, m = A.shape[0] // 2, A.shape[1] // 2
        A11, A12 = A[:n, :m], A[:n, m:]
        A21, A22 = A[n:, :m], A[n:, m:]

        U_re = 0.5 * (A11 + A22)
        U_im = 0.5 * (A21 - A12)
        W_re = 0.5 * (A11 - A22)
        W_im = 0.5 * (A12 + A21)

        U_re_q, U_im_q = quantize_complex_tensor(U_re, U_im)
        W_re_q, W_im_q = quantize_complex_tensor(W_re, W_im)

        A11_q = W_re_q + U_re_q
        A12_q = W_im_q - U_im_q
        A21_q = W_im_q + U_im_q
        A22_q = -W_re_q + U_re_q

        A_quant_top = torch.cat([A11_q, A12_q], dim=1)
        A_quant_bottom = torch.cat([A21_q, A22_q], dim=1)
        A_quant = torch.cat([A_quant_top, A_quant_bottom], dim=0)

        module.weight.data = A_quant.to(A.dtype)

    model.apply(lambda module: quantize_linear_layer(module) if isinstance(module, nn.Linear) else None)
    print("Complex-inspired quantization completed.")
    return model

def apply_bitnet_quantization(model: nn.Module):
    """Apply BitNet 1-bit quantization to real-valued model"""
    print("Applying BitNet (true 1-bit, affine) quantization to real-valued model...")
    
    @torch.no_grad()
    def quantize_linear_layer(module: nn.Linear):
        scale = module.weight.data.abs().mean()
        alpha = module.weight.data.mean()
        centered_weights = module.weight.data - alpha
        binarized_weights = torch.where(centered_weights > 0, 1.0, -1.0)
        module.weight.data = binarized_weights.to(module.weight.data.dtype) * scale

    model.apply(lambda module: quantize_linear_layer(module) if isinstance(module, nn.Linear) else None)
    print("BitNet quantization completed.")
    return model

def apply_bitnet_1_58bit_quantization_standard(model: nn.Module):
    """Apply BitNet 1.58-bit quantization to real-valued model (quantize to {-1, 0, +1})"""
    print("Applying BitNet 1.58-bit (absmean threshold) quantization to real-valued model...")
    
    @torch.no_grad()
    def quantize_linear_layer(module: nn.Linear):
        W = module.weight.data
        gamma = W.abs().mean()
        W_normalized = W / (gamma + 1e-5)
        W_quantized = torch.clamp(torch.round(W_normalized), -1.0, 1.0)
        module.weight.data = W_quantized.to(W.dtype) * gamma
    
    model.apply(lambda module: quantize_linear_layer(module) if isinstance(module, nn.Linear) else None)
    print("BitNet 1.58-bit (absmean threshold) quantization completed.")
    return model

def apply_bitnet_1_58bit_quantization_variant(model: nn.Module, threshold: float = 0.5):
    """Apply BitNet 1.58-bit quantization to real-valued model (quantize to {-1, 0, +1})"""
    print("Applying BitNet 1.58-bit (ternary) quantization to real-valued model...")
    
    @torch.no_grad()
    def quantize_linear_layer(module: nn.Linear):
        gamma = module.weight.data.abs().mean()
        normalized_weights = module.weight.data / (gamma + 1e-5)
        adaptive_threshold = threshold
        ternary_weights = torch.zeros_like(normalized_weights)
        ternary_weights[normalized_weights > adaptive_threshold] = 1.0
        ternary_weights[normalized_weights < -adaptive_threshold] = -1.0
        module.weight.data = ternary_weights.to(module.weight.data.dtype) * gamma
    
    model.apply(lambda module: quantize_linear_layer(module) if isinstance(module, nn.Linear) else None)
    print("BitNet 1.58-bit quantization completed.")
    return model

def minmax_1bit_quantize_dequantize(w: torch.Tensor) -> torch.Tensor:
    """Apply 1-bit Min-Max quantization and dequantization to weight tensor"""
    min_val = w.min()
    max_val = w.max()
    scale = (max_val - min_val) / 1.0
    zero_point = min_val

    if abs(scale) < 1e-9:
        return w

    quantized_w = torch.round((w - zero_point) / scale)
    dequantized_w = quantized_w * scale + zero_point
    
    return dequantized_w.to(w.dtype)

def apply_minmax_1bit_quantization(model: nn.Module):
    """Apply Min-Max 1-bit quantization to real-valued model"""
    print("Applying Min-Max (1-bit) quantization to real-valued model...")
    
    @torch.no_grad()
    def quantize_linear_layer(module: nn.Linear):
        module.weight.data = minmax_1bit_quantize_dequantize(module.weight.data)

    model.apply(lambda module: quantize_linear_layer(module) if isinstance(module, nn.Linear) else None)
    
    print("Min-Max 1-bit quantization completed.")
    return model

def symmetric_minmax_1bit_quantize_dequantize(w: torch.Tensor) -> torch.Tensor:
    """Apply symmetric 1-bit Min-Max quantization to weight tensor (quantize to {-1, 1})"""
    max_abs = w.abs().max()
    scale = max_abs

    if scale < 1e-9:
        return w

    quantized_w = (w / scale).sign()
    dequantized_w = quantized_w * scale
    
    return dequantized_w.to(w.dtype)

def apply_symmetric_minmax_1bit_quantization(model: nn.Module):
    """Apply symmetric Min-Max 1-bit quantization to real-valued model"""
    print("Applying symmetric Min-Max (1-bit, to {-1, 1}) quantization to real-valued model...")
    
    @torch.no_grad()
    def quantize_linear_layer(module: nn.Linear):
        module.weight.data = symmetric_minmax_1bit_quantize_dequantize(module.weight.data)

    model.apply(lambda module: quantize_linear_layer(module) if isinstance(module, nn.Linear) else None)
    
    print("Symmetric Min-Max 1-bit quantization completed.")
    return model

class BitNetQuantSTE(torch.autograd.Function):
    """BitNet STE: quantize in forward, pass gradients in backward"""
    @staticmethod
    def forward(ctx, w):
        scale = w.abs().mean()
        alpha = w.mean()
        centered_w = w - alpha
        binarized_w = torch.where(centered_w > 0, 1.0, -1.0).to(w.dtype)
        quantized_w = binarized_w * scale
        return quantized_w

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class BitNet1_58QuantSTE(torch.autograd.Function):
    """BitNet 1.58-bit STE: quantize to {-1, 0, +1}, pass gradients in backward"""
    @staticmethod
    def forward(ctx, w):
        gamma = w.abs().mean()
        w_normalized = w / (gamma + 1e-5)
        w_quantized = torch.clamp(torch.round(w_normalized), -1.0, 1.0)
        quantized_w = (w_quantized * gamma).to(w.dtype)
        return quantized_w
    
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output


class PhaseQuantSTE(torch.autograd.Function):
    """Complex-Phase STE: quantize in forward, pass gradients in backward"""
    @staticmethod
    def forward(ctx, w_real, w_imag):
        phase = torch.angle(w_real + 1j * w_imag)
        
        real_pos = (phase >= -math.pi / 4) & (phase < math.pi / 4)
        real_neg = (phase >= 3 * math.pi / 4) | (phase < -3 * math.pi / 4)
        imag_pos = (phase >= math.pi / 4) & (phase < 3 * math.pi / 4)
        imag_neg = (phase >= -3 * math.pi / 4) & (phase < -math.pi / 4)

        mask_real = real_pos | real_neg
        mask_imag = imag_pos | imag_neg
        
        s_re = w_real[mask_real].abs().mean() if mask_real.any() else torch.tensor(0.0, device=w_real.device)
        s_im = w_imag[mask_imag].abs().mean() if mask_imag.any() else torch.tensor(0.0, device=w_imag.device)
        
        s_re = torch.clamp(s_re, min=1e-6)
        s_im = torch.clamp(s_im, min=1e-6)
        
        qw_real = torch.zeros_like(w_real)
        qw_imag = torch.zeros_like(w_imag)
        
        qw_real[real_pos] = 1.0
        qw_real[real_neg] = -1.0
        qw_imag[imag_pos] = 1.0
        qw_imag[imag_neg] = -1.0
        
        qw_real_scaled = qw_real * s_re
        qw_imag_scaled = qw_imag * s_im
        
        return qw_real_scaled.to(w_real.dtype), qw_imag_scaled.to(w_imag.dtype)

    @staticmethod
    def backward(ctx, grad_w_real, grad_w_imag):
        return grad_w_real, grad_w_imag

class PhaseQuantSTE_V2(torch.autograd.Function):
    """Two-step residual quantization"""

    @staticmethod
    def forward(ctx, w_real: torch.Tensor, w_imag: torch.Tensor):
        qw_real_o1, qw_imag_o1 = PhaseQuantSTE.apply(w_real, w_imag)
        error_real = w_real - qw_real_o1
        error_imag = w_imag - qw_imag_o1
        qw_real_o2, qw_imag_o2 = PhaseQuantSTE.apply(error_real, error_imag)
        qw_real = qw_real_o1 + qw_real_o2
        qw_imag = qw_imag_o1 + qw_imag_o2
        return qw_real, qw_imag

    @staticmethod
    def backward(ctx, grad_real, grad_imag):
        return grad_real, grad_imag


class PhaseQuantSTE_V3(torch.autograd.Function):
    """Three-step residual quantization"""

    @staticmethod
    def forward(ctx, w_real: torch.Tensor, w_imag: torch.Tensor):
        qw_real_o1, qw_imag_o1 = PhaseQuantSTE.apply(w_real, w_imag)
        error_real_1 = w_real - qw_real_o1
        error_imag_1 = w_imag - qw_imag_o1
        qw_real_o2, qw_imag_o2 = PhaseQuantSTE.apply(error_real_1, error_imag_1)
        error_real_2 = error_real_1 - qw_real_o2
        error_imag_2 = error_imag_1 - qw_imag_o2
        qw_real_o3, qw_imag_o3 = PhaseQuantSTE.apply(error_real_2, error_imag_2)
        qw_real = qw_real_o1 + qw_real_o2 + qw_real_o3
        qw_imag = qw_imag_o1 + qw_imag_o2 + qw_imag_o3
        return qw_real, qw_imag

    @staticmethod
    def backward(ctx, grad_real, grad_imag):
        return grad_real, grad_imag


class PhaseQuantSTE_V4(torch.autograd.Function):
    """Four-step residual quantization"""

    @staticmethod
    def forward(ctx, w_real: torch.Tensor, w_imag: torch.Tensor):
        qw_real_o1, qw_imag_o1 = PhaseQuantSTE.apply(w_real, w_imag)
        error_real_1 = w_real - qw_real_o1
        error_imag_1 = w_imag - qw_imag_o1
        qw_real_o2, qw_imag_o2 = PhaseQuantSTE.apply(error_real_1, error_imag_1)
        error_real_2 = error_real_1 - qw_real_o2
        error_imag_2 = error_imag_1 - qw_imag_o2
        qw_real_o3, qw_imag_o3 = PhaseQuantSTE.apply(error_real_2, error_imag_2)
        error_real_3 = error_real_2 - qw_real_o3
        error_imag_3 = error_imag_2 - qw_imag_o3
        qw_real_o4, qw_imag_o4 = PhaseQuantSTE.apply(error_real_3, error_imag_3)
        qw_real = qw_real_o1 + qw_real_o2 + qw_real_o3 + qw_real_o4
        qw_imag = qw_imag_o1 + qw_imag_o2 + qw_imag_o3 + qw_imag_o4
        return qw_real, qw_imag

    @staticmethod
    def backward(ctx, grad_real, grad_imag):
        return grad_real, grad_imag
