#!/usr/bin/env python3
"""Генерация in.dat, AData.dat, xData.dat: python scripts/generate_data.py --M 7 --N 5 --out data/uneven_7x5"""

import argparse
import os

import numpy as np


def generate_test_data(M, N, seed, output_dir):
    rng = np.random.default_rng(seed)
    A = rng.random((M, N))
    x = rng.random(N)

    os.makedirs(output_dir, exist_ok=True)
    np.savetxt(os.path.join(output_dir, "AData.dat"), A.reshape(-1), fmt="%.17g")
    np.savetxt(os.path.join(output_dir, "xData.dat"), x, fmt="%.17g")
    with open(os.path.join(output_dir, "in.dat"), "w") as f:
        f.write(f"{N}\n{M}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Генерация тестовых данных")
    parser.add_argument("--M", type=int, default=5, help="число строк")
    parser.add_argument("--N", type=int, default=3, help="число столбцов")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", required=True, help="каталог для файлов (перезаписываются)"
    )
    args = parser.parse_args()
    generate_test_data(args.M, args.N, args.seed, args.out)
    print(f"Generated M={args.M}, N={args.N} in {args.out}")
