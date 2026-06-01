"""
Split a 2-bit code CSV (e.g., *_code_bit2.csv) into bit1 (axis) and bit0 (sign) CSVs.

Code format per element: two characters "ab"
  - a (bit1) = axis (0=real, 1=imag)
  - b (bit0) = sign (0=positive/zero, 1=negative)

Usage:
  python split_bit2.py --csv dumps/U_code_bit2.csv --out_prefix dumps/U_code_split
Generates dumps/U_code_split_bit1.csv and dumps/U_code_split_bit0.csv
"""

import argparse
from pathlib import Path

import pandas as pd


def main():
    ap = argparse.ArgumentParser(description="Split 2-bit code CSV into bit1 (axis) and bit0 (sign) CSVs.")
    ap.add_argument("--csv", required=True, help="Path to 2-bit code CSV (strings like 00/01/10/11).")
    ap.add_argument("--out_prefix", required=True, help="Prefix for output files.")
    args = ap.parse_args()

    df = pd.read_csv(args.csv, header=None, dtype=str)
    bit1 = df.applymap(lambda s: int(str(s)[0]))
    bit0 = df.applymap(lambda s: int(str(s)[1]))

    out1 = Path(f"{args.out_prefix}_bit1.csv")
    out0 = Path(f"{args.out_prefix}_bit0.csv")
    bit1.to_csv(out1, header=False, index=False)
    bit0.to_csv(out0, header=False, index=False)
    print(f"Saved {out1}")
    print(f"Saved {out0}")


if __name__ == "__main__":
    main()
