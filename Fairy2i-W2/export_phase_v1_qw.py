"""
Export PhaseQuant V1 quantized weights (qw_real/qw_imag) and a combined view.

Outputs four CSVs (real/imag for U and W) and two combined CSVs where each
element is rendered like "0.5-0.2i".
"""

import argparse
import math
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM

from model_module.quantization import PhaseQuantSTE


def _decompose_weight(A: torch.Tensor):
    """Split real-valued A (2n x 2m) into U/W real & imag parts."""
    n, m = A.shape[0] // 2, A.shape[1] // 2
    A11, A12 = A[:n, :m], A[:n, m:]
    A21, A22 = A[n:, :m], A[n:, m:]

    U_re = 0.5 * (A11 + A22)
    U_im = 0.5 * (A21 - A12)
    W_re = 0.5 * (A11 - A22)
    W_im = 0.5 * (A12 + A21)
    return U_re, U_im, W_re, W_im


def _phasequant_v1(real: torch.Tensor, imag: torch.Tensor):
    """Apply PhaseQuant V1 (STE forward) to get quantized real/imag (scaled)."""
    qw_real, qw_imag = PhaseQuantSTE.apply(real, imag)
    return qw_real.detach(), qw_imag.detach()


def _phasequant_v1_code(real: torch.Tensor, imag: torch.Tensor):
    """Reproduce PhaseQuant V1 code (±1/0) without scale."""
    phase = torch.angle(real + 1j * imag)
    real_pos = (phase >= -math.pi / 4) & (phase < math.pi / 4)
    real_neg = (phase >= 3 * math.pi / 4) | (phase < -3 * math.pi / 4)
    imag_pos = (phase >= math.pi / 4) & (phase < 3 * math.pi / 4)
    imag_neg = (phase >= -3 * math.pi / 4) & (phase < -math.pi / 4)

    code_re = torch.zeros_like(real)
    code_im = torch.zeros_like(imag)
    code_re[real_pos] = 1.0
    code_re[real_neg] = -1.0
    code_im[imag_pos] = 1.0
    code_im[imag_neg] = -1.0
    return code_re, code_im


def _format_complex_block(qw_real: torch.Tensor, qw_imag: torch.Tensor, vis: int | None):
    """Render block as strings like '0.5-0.2i'. If vis is None, use full matrix."""
    r = qw_real.cpu().numpy() if vis is None else qw_real[:vis, :vis].cpu().numpy()
    i = qw_imag.cpu().numpy() if vis is None else qw_imag[:vis, :vis].cpu().numpy()

    def fmt(a, b):
        a_str = f"{a:.6f}".rstrip("0").rstrip(".") if a != 0 else "0"
        b_str = f"{abs(b):.6f}".rstrip("0").rstrip(".") if b != 0 else "0"
        if b == 0:
            return a_str
        sign = "-" if b < 0 else "+"
        # compress 1i to i for readability
        if b_str == "1":
            b_part = "i"
        else:
            b_part = f"{b_str}i"
        if a_str == "0":
            return f"{sign}{b_part}" if sign == "-" else b_part
        return f"{a_str}{sign}{b_part}"

    return pd.DataFrame([[fmt(a, b) for a, b in zip(row_r, row_i)] for row_r, row_i in zip(r, i)])


def _save_matrix(t: torch.Tensor, path: Path, vis: int | None):
    data = t.cpu().numpy() if vis is None else t[:vis, :vis].cpu().numpy()
    df = pd.DataFrame(data)
    df.to_csv(path, header=False, index=False)
    print(f"Saved {path}")


def _save_combined(qr: torch.Tensor, qi: torch.Tensor, path: Path, vis: int | None):
    df = _format_complex_block(qr, qi, vis)
    df.to_csv(path, header=False, index=False)
    print(f"Saved {path}")


def _save_bitcode(code_re: torch.Tensor, code_im: torch.Tensor, path: Path, vis: int | None):
    """
    Save 2-bit code per element as strings:
      bit1 = axis (0=real, 1=imag), bit0 = sign (0=positive/zero, 1=negative)
    """
    cr = code_re.cpu().numpy() if vis is None else code_re[:vis, :vis].cpu().numpy()
    ci = code_im.cpu().numpy() if vis is None else code_im[:vis, :vis].cpu().numpy()

    def encode(r, i):
        if r != 0 and i == 0:
            axis, sign = 0, (0 if r > 0 else 1)  # real
        elif i != 0 and r == 0:
            axis, sign = 1, (0 if i > 0 else 1)  # imag
        elif r == 0 and i == 0:
            axis, sign = 0, 0  # default axis real for zero
        else:  # both non-zero should not happen; pick real axis
            axis, sign = 0, (0 if r > 0 else 1)
        return f"{axis}{sign}"

    table = [[encode(r, i) for r, i in zip(row_r, row_i)] for row_r, row_i in zip(cr, ci)]
    pd.DataFrame(table).to_csv(path, header=False, index=False)
    print(f"Saved {path}")


def main():
    parser = argparse.ArgumentParser(description="Export PhaseQuant V1 qw_real/qw_imag and combined view.")
    parser.add_argument("--model_path", required=True, help="Path or repo id of the model.")
    parser.add_argument("--layer_name", required=True, help="Layer name, e.g., model.layers.0.self_attn.q_proj")
    parser.add_argument("--device", default="cpu", help="Device for loading model (cpu/cuda).")
    parser.add_argument("--vis_size", type=int, default=128, help="Top-left block size to save.")
    parser.add_argument("--output_dir", default=".", help="Where to write CSVs.")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading model from {args.model_path}...")
    with torch.no_grad():
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=torch.float32,
            device_map=args.device,
            trust_remote_code=True,
        )
        target_layer = dict(model.named_modules())[args.layer_name]
        A = target_layer.weight.detach().float().cpu()

        U_re, U_im, W_re, W_im = _decompose_weight(A)
        vis = None if args.vis_size == -1 else args.vis_size

        U_code_re, U_code_im = _phasequant_v1_code(U_re, U_im)
        W_code_re, W_code_im = _phasequant_v1_code(W_re, W_im)
        U_qr, U_qi = _phasequant_v1(U_re, U_im)
        W_qr, W_qi = _phasequant_v1(W_re, W_im)

        # raw code (±1/0)
        _save_matrix(U_code_re, out_dir / "U_code_real_01.csv", vis)
        _save_matrix(U_code_im, out_dir / "U_code_imag_01.csv", vis)
        _save_matrix(W_code_re, out_dir / "W_code_real_01.csv", vis)
        _save_matrix(W_code_im, out_dir / "W_code_imag_01.csv", vis)
        _save_bitcode(U_code_re, U_code_im, out_dir / "U_code_bit2_01.csv", vis)
        _save_bitcode(W_code_re, W_code_im, out_dir / "W_code_bit2_01.csv", vis)

        # scaled quantized weights (qw_real/qw_imag)
        _save_matrix(U_qr, out_dir / "U_qw_real_01.csv", vis)
        _save_matrix(U_qi, out_dir / "U_qw_imag_01.csv", vis)
        _save_matrix(W_qr, out_dir / "W_qw_real_01.csv", vis)
        _save_matrix(W_qi, out_dir / "W_qw_imag_01.csv", vis)

        _save_combined(U_qr, U_qi, out_dir / "U_qw_combined_01.csv", vis)
        _save_combined(W_qr, W_qi, out_dir / "W_qw_combined_01.csv", vis)

        print("Done.")


if __name__ == "__main__":
    main()
