def fp4_e2m1_block_round(x: torch.Tensor) -> torch.Tensor:
    """
    Vectorized nvfp4 2-level quantization function
    """

    # e2m1_bounds = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5])
    # e2m1_values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])

    sign_bit = torch.sign(x)
    x_abs = x.abs()

    result = torch.where(x_abs <= 0.25,0,
             torch.where(x_abs < 0.75, 0.5,
             torch.where(x_abs <= 1.25, 1.0, 
             torch.where(x_abs < 1.75, 1.5,
             torch.where(x_abs <= 2.5, 2,
             torch.where(x_abs < 3.5, 3,
             torch.where(x_abs <= 5, 4, 6)))))))
    
    return result * sign_bit


class SteQuantizer(torch.autograd.Function):

    def backward(ctx, *grad_output):
        return (
            grad_output[0].clone(),
            None,
            None,
            None,
        )


@torch.compile
def clamp_abs(t: torch.Tensor, min: float = 1e-5):
    return torch.copysign(torch.clamp(torch.abs(t), min=min), t)


@torch.compile
def block_scale_rounding_grid(scale_format: str, block_scales: torch.Tensor) -> torch.Tensor:
    """
    Quantizes a tensor to a specified unsigned floating point or integer format 
    using Round-Up (Ceiling).

    Args:
        scale_format (str): Format string. Supports:
                 'e{x}m{y}', e.g., 'e4m3' or 'e5m2' (floating point)
                 'u{n}', e.g., 'u4' (unsigned integer)
        block_scales (torch.Tensor): Input tensor to be quantized.

    Returns:
        torch.Tensor: Quantized tensor (float) with values mapped to the format's grid.
    """
    
    # Try to parse as unsigned integer format u{n}
    match_u = re.match(r'u(\d+)', scale_format)
    if match_u:
        n_bits = int(match_u.group(1))
        max_val = 2 ** n_bits - 1
        step_size = 1.0
        # Handle sign separately since u{n} format only represents positive values
        sign = torch.sign(block_scales)
        quantized = torch.round(torch.abs(block_scales) / step_size)
        quantized = torch.clamp(quantized, 0, max_val)
        return quantized * step_size * sign
    
    # Parse as floating point format e{x}m{y}
    match = re.match(r'e(\d+)m(\d+)', scale_format)
    if not match:
        raise ValueError(f"Invalid format string '{scale_format}'. Expected 'e{{x}}m{{y}}' or 'u{{n}}'.")
    
    n_exponent_bits = int(match.group(1))
    n_mantissa_bits = int(match.group(2))
    
    # Extract Sign and Absolute Value
    sign = torch.sign(block_scales)
    vals = torch.abs(block_scales)
    
    # Calculate Floating Point Constants
    bias = 2 ** (n_exponent_bits - 1) - 1
    min_exponent_val = 1 - bias
    max_exponent_idx = (2 ** n_exponent_bits) - 1
    max_effective_exp = max_exponent_idx - bias

    # Max mantissa
    full_mantissa_val = 2.0 - (2.0 ** (-n_mantissa_bits))
    lsb_val = 2.0 ** (-n_mantissa_bits)
    max_mantissa_val = full_mantissa_val - lsb_val 
    # 对于 ue4m3: 1.875 - 0.125 = 1.75
    max_representable_val = max_mantissa_val * (2.0 ** max_effective_exp)

    vals_safe = vals.clone()
    vals_safe[vals == 0] = 1e-32 
    
    # Calculate floor(log2(v)) to find the exponent range.
    log2_vals = torch.floor(torch.log2(vals_safe))
    target_exponent = torch.clamp(log2_vals, min=min_exponent_val, max=max_effective_exp)
    
    # Finest resolution: 2^E * 2^(- mantissa_bits)
    step_size = torch.pow(2.0, target_exponent - n_mantissa_bits)
    quantized_abs = torch.ceil(vals / step_size) * step_size
    quantized_abs = torch.clamp(quantized_abs, max=max_representable_val)
    
    return quantized_abs * sign


@torch.compile
def get_sym_scales(
    max_int: int,
    min_int: int,
    max_val: torch.Tensor,
    min_val: torch.Tensor,
    asymax: bool = False,
):
    eps = torch.tensor(1e-5, dtype=max_val.dtype, device=max_val.device)
    sxx = max_val / max_int
    snn = min_val / min_int
    spos = torch.where(sxx > snn, sxx, snn)

    if not asymax:
        return spos.clamp(min=eps).reciprocal()

    sxn = max_val / min_int
    snx = min_val / max_int
    sneg = torch.where(sxn < snx, sxn, snx)

    scales = torch.where(spos.abs() < sneg.abs(), spos, sneg)

    return clamp_abs(scales).reciprocal()


class SteIntNAsymQuantizer(SteQuantizer):

    @staticmethod
    def _compute_outer_scale(x, qconfig, is_weight, block_factor_threshold = 1e4):
        scale_format = qconfig.block_scale_factor_format
        
        # Try to parse as unsigned integer format u{n}
        match_u = re.match(r'u(\d+)', scale_format)
        if match_u:
            n_bits = int(match_u.group(1))
            max_value = 2 ** n_bits - 1
        else:
            # Parse as floating point format e{x}m{y}
            match = re.match(r'e(\d+)m(\d+)', scale_format)
            if not match:
                raise ValueError(f"Invalid format string '{scale_format}'. Expected 'e{{x}}m{{y}}' or 'u{{n}}'.")
            
            n_exponent_bits = int(match.group(1))
            n_mantissa_bits = int(match.group(2))

            max_value = 2.0 ** (2.0 ** (n_exponent_bits - 1)) * (2.0 - 2.0 ** (- n_mantissa_bits))
            if max_value > block_factor_threshold:
                raise ValueError("Block Scale Factor Dyanmic Range Exceed Threadhold!")
            
        if qconfig.dtype == "nvfp4" or qconfig.dtype == "mxfp4":
            max_int = 6
        else:
            raise LookupError(f"Undefined dtype '{qconfig.dtype}' for two level out scale factor computing.")

        eps = torch.tensor(1e-5, dtype=x.dtype, device=x.device)
        
        if is_weight:
            x_amax = torch.max(torch.abs(x)).clamp(min=eps)
        else:
            x_amax = torch.max(torch.abs(x), dim=-1, keepdim=True)[0].clamp(min=eps)
            
        outer_scale_factor = x_amax / (max_value * max_int)
        return outer_scale_factor.clamp(min=eps)

    @staticmethod
    def _compute_inner_scales_and_params(x, qconfig, pre_scale=None):
        n_bits = int(qconfig.n_bits)
        eps = torch.tensor(1e-5, dtype=x.dtype, device=x.device)
        
        if qconfig.dtype in ["int1.58", "nvfp4", "mxfp4"]:
            if qconfig.dtype == "int1.58":
                max_int = 1
                min_int = -1
                round_fn = torch.round
            elif qconfig.dtype == "nvfp4" or qconfig.dtype == "mxfp4":
                max_int = 6
                min_int = -6
                round_fn = fp4_e2m1_block_round

            if qconfig.scale_fn == "absmax":
                scale_ref = x.abs().amax(dim=1, keepdim=True)
            elif qconfig.scale_fn == "absmean":
                scale_ref = x.abs().mean(dim=1, keepdim=True)
            elif qconfig.scale_fn == "absmax_0_75":
                scale_ref = x.abs().amax(dim=1, keepdim=True) * 0.75
            elif qconfig.scale_fn == "absmax_0_9":
                scale_ref = x.abs().amax(dim=1, keepdim=True) * 0.9
            else:
                raise ValueError(f"scale_fn={qconfig.scale_fn}: not supported")
            
            # scales = max_int / (scale_ref).clamp(min=1e-5)
            scale_reciprocal = scale_ref / max_int

            if qconfig.dtype == "nvfp4" or qconfig.dtype == "mxfp4":
                scale_reciprocal = block_scale_rounding_grid(qconfig.block_scale_factor_format, scale_reciprocal)

            scales = scale_reciprocal.clamp(min=eps).reciprocal()

        else:
            round_fn = torch.round
            max_val = x.amax(dim=1, keepdim=True)
            min_val = x.amin(dim=1, keepdim=True)

            if qconfig.zero_dtype == "":
                max_int = 2 ** (n_bits - 1) - 1
                min_int = -2 ** (n_bits - 1)

                if qconfig.two_level_scale:
                    # For two_level_scale, need to compute max_val first
                    scale_reciprocal = max_val.abs() / max_int
                    scale_reciprocal = block_scale_rounding_grid(qconfig.block_scale_factor_format, scale_reciprocal)
                    scales = scale_reciprocal.clamp(min=eps).reciprocal()
                else:
                    scales = get_sym_scales(max_int, min_int, max_val, min_val, asymax=(qconfig.scale_fn == "asymax"))
            else:
                max_int = 2 ** n_bits - 1
                min_int = 0
                scales = max_int / (max_val - min_val).clamp(min=eps)

        # Handle QAT scale update - update scales before computing zeros
        post_scale = None
        if pre_scale is not None:
            orin_shape = scales.shape

            num_groups = pre_scale.shape[0]
            batch_size = scales.shape[0] // num_groups
            scales_grouped = scales.reshape(num_groups, batch_size, 1)
            scales_reduced = scales_grouped.amin(dim=1, keepdim=True).squeeze(1)  # [num_groups, 1]
            
            post_scale = torch.where(
                pre_scale == 0.0,
                scales_reduced,
                torch.min(pre_scale, scales_reduced)
            )

            # Clamp post_scale to fp16 range to ensure numerical stability
            fp16_info = torch.finfo(torch.float16)
            post_scale = torch.clamp(post_scale, min=fp16_info.min, max=fp16_info.max)
            
            # Use updated post_scale for quantization
            scales = post_scale.repeat_interleave(batch_size, dim=0)  # [num_groups * batch_size, 1]

            assert scales.shape == orin_shape, "Scale shape changed after QAT scale update!"
        
        # Compute zeros based on final scales
        if qconfig.zero_dtype == "":
            zeros = torch.zeros_like(scales)
        else:
            zeros = (-torch.round(min_val * scales)).clamp_(min_int, max_int)

        return scales, zeros, max_int, min_int, round_fn, post_scale

    @staticmethod
    def _apply_inner_quantization(x, qconfig, pre_scale=None):
        scales, zeros, max_int, min_int, round_fn, post_scale = SteIntNAsymQuantizer._compute_inner_scales_and_params(x, qconfig, pre_scale)
        
        # scales already contain the updated post_scale if pre_scale is provided
        x_q = (torch.clamp(round_fn(x * scales) + zeros, min_int, max_int) - zeros) / scales
        
        return x_q, post_scale if pre_scale is not None else None

    @staticmethod
    def forward(ctx, x, qconfig: QuantConfig, is_weight: bool, pre_scale: torch.Tensor = None):
        org_w_shape = x.shape
        org_dtype = x.dtype
        pre_scale_dtype = pre_scale.dtype if pre_scale is not None else None
        outer_scale_factor = None
        post_scale = None

        # Level 2: Outer Scale Processing
        if qconfig.two_level_scale:
            outer_scale_factor = SteIntNAsymQuantizer._compute_outer_scale(x, qconfig, is_weight)
            x = x / outer_scale_factor

        # Reshape for Blocking
        group_size = qconfig.group_size
        if group_size > 0:
            assert org_w_shape[-1] % group_size == 0
            shape = (-1, group_size)
        elif group_size == -1:
            shape = (-1, org_w_shape[-1])
        elif group_size == 0:
            shape = (1, -1)
        else:
            raise ValueError(f"group_size={group_size}: not supported")

        x = x.reshape(*shape)

        if pre_scale is not None:
            pre_scale = pre_scale.to(org_dtype)

        x, post_scale = SteIntNAsymQuantizer._apply_inner_quantization(x, qconfig, pre_scale)

        x = x.reshape(org_w_shape)

        # Level 2: Outer Scale Restore
        if qconfig.two_level_scale:
            x = x * outer_scale_factor

        if post_scale is not None:
            return x.to(org_dtype), post_scale.to(pre_scale_dtype) if pre_scale is not None else None
        return x.to(org_dtype)
