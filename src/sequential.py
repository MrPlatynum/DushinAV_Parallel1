#!/usr/bin/env python3
"""Последовательное умножение матрицы на вектор (эталон для параллельных версий)."""

import argparse
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_path(filename):
    # Запуск возможен и из корня проекта, и из src/ (так запускаются тесты CI).
    path = Path(filename)
    if path.is_absolute() or path.exists():
        return path
    return PROJECT_ROOT / path


def read_numbers(filename):
    text = resolve_path(filename).read_text(encoding="utf-8")
    return np.array(text.split(), dtype=np.float64)


def read_params(filename="data/in.dat"):
    """Возвращает (N, M) в порядке записи в файле."""
    values = resolve_path(filename).read_text(encoding="utf-8").split()
    if len(values) < 2:
        raise ValueError(f"{filename}: ожидаются два числа N и M")
    N, M = int(values[0]), int(values[1])
    if N <= 0 or M <= 0:
        raise ValueError(f"{filename}: размеры матрицы должны быть положительными")
    return N, M


def read_matrix(filename="data/AData.dat", M=None, N=None):
    if M is None or N is None:
        raise ValueError("read_matrix: нужно указать M и N")
    data = read_numbers(filename)
    if data.size != M * N:
        raise ValueError(
            f"{filename}: прочитано {data.size} чисел, ожидалось M*N = {M * N}"
        )
    return data.reshape(M, N)


def read_vector(filename="data/xData.dat", N=None):
    x = read_numbers(filename)
    if N is not None and x.size != N:
        raise ValueError(f"{filename}: длина вектора {x.size}, ожидалось N = {N}")
    return x


def read_input(data_dir="data"):
    data_dir = Path(data_dir)
    N, M = read_params(data_dir / "in.dat")
    A = read_matrix(data_dir / "AData.dat", M, N)
    x = read_vector(data_dir / "xData.dat", N)
    return A, x


def write_vector(filename, b):
    np.savetxt(filename, b, fmt="%.15e")


def sequential_mat_vec_mult(A, x):
    M, N = A.shape
    b = np.empty(M, dtype=np.float64)
    for j in range(M):
        s = 0.0
        for i in range(N):
            s += A[j, i] * x[i]
        b[j] = s
    return b


def main():
    parser = argparse.ArgumentParser(
        description="Последовательное умножение матрицы на вектор"
    )
    parser.add_argument(
        "--data-dir", default="data", help="каталог с in.dat, AData.dat, xData.dat"
    )
    parser.add_argument("--output", default="Results_sequential.dat")
    args = parser.parse_args()

    A, x = read_input(args.data_dir)
    M, N = A.shape

    t0 = time.perf_counter()
    b = sequential_mat_vec_mult(A, x)
    t_loops = time.perf_counter() - t0

    t0 = time.perf_counter()
    b_ref = np.dot(A, x)
    t_numpy = time.perf_counter() - t0

    ok = np.allclose(b, b_ref, rtol=1e-12, atol=1e-12)
    write_vector(args.output, b)

    print(f"M = {M}, N = {N}")
    print(f"Execution time (python loops): {t_loops:.6f} seconds")
    print(f"Execution time (numpy.dot):    {t_numpy:.6f} seconds")
    print(f"Check with numpy.dot: {'OK' if ok else 'MISMATCH'}")
    print(f"Result written to {args.output}")


if __name__ == "__main__":
    main()
