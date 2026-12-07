#!/usr/bin/env python3
"""Эксперимент по производительности; результаты сохраняются в report/."""

import os

# Иначе numpy.dot в последовательной версии сам использовал бы несколько ядер.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import csv  # noqa: E402
import json  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from sequential import sequential_mat_vec_mult  # noqa: E402

# (M, N, повторов для MPI, повторов для python-циклов)
SIZES = [(200, 100, 300, 20), (1000, 1000, 100, 3), (4000, 4000, 20, 1)]
PROCS = [1, 2, 4, 8]
REPORT = ROOT / "report"
VERSIONS = (("send_recv", "Send/Recv", "o"), ("scatterv", "Scatterv/Gatherv", "s"))


def median_time(func, repeats):
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        func()
        times.append(time.perf_counter() - t0)
    return float(np.median(times))


def sequential_times(M, N, loop_repeats):
    rng = np.random.default_rng(42)
    A, x = rng.random((M, N)), rng.random(N)
    np.dot(A, x)
    return {
        "numpy": median_time(lambda: np.dot(A, x), 200),
        "loops": median_time(lambda: sequential_mat_vec_mult(A, x), loop_repeats),
    }


def run_parallel(M, N, p, repeats):
    mpiexec = os.environ.get("MPIEXEC") or shutil.which("mpiexec")
    if mpiexec is None:
        sys.exit(
            "mpiexec не найден: добавьте MPI в PATH или задайте переменную MPIEXEC"
        )
    worker = str(ROOT / "scripts" / "benchmark_worker.py")
    cmd = [mpiexec, "-n", str(p), sys.executable, worker, str(M), str(N), str(repeats)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])


def plot(rows, seq):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sizes = sorted({(r["M"], r["N"]) for r in rows}, key=lambda s: s[0] * s[1])
    fig, axes = plt.subplots(2, len(sizes), figsize=(5 * len(sizes), 8.4))

    for ax, (M, N) in zip(axes[0], sizes):
        sub = [r for r in rows if (r["M"], r["N"]) == (M, N)]
        ps = [r["p"] for r in sub]
        t_seq = seq[(M, N)]["numpy"]
        for key, label, marker in VERSIONS:
            speedup = [t_seq / r[key]["total"] for r in sub]
            ax.plot(ps, speedup, marker=marker, label=f"{label}: полное время")
        compute = [sub[0]["compute_only"] / r["compute_only"] for r in sub]
        ax.plot(ps, compute, "--", marker="^", label="только счёт, A уже распределена")
        ax.plot(ps, ps, ":", color="gray", label="идеальное S = p")
        ax.axhline(1.0, color="black", linewidth=0.8)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(ps, [str(p) for p in ps])
        ax.set_title(f"{M} x {N}: ускорение")
        ax.set_xlabel("число процессов p")
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("S = T_seq(numpy) / T_par")
    axes[0][0].legend(fontsize=8)

    phases = (
        ("distribute", "рассылка A и x"),
        ("compute", "счёт"),
        ("collect", "сбор b"),
    )
    for ax, (M, N) in zip(axes[1], sizes):
        sub = [r for r in rows if (r["M"], r["N"]) == (M, N)]
        runs = [(r, key) for r in sub for key, _, _ in VERSIONS]
        labels = [
            f"p={r['p']}\n{'S/R' if key == 'send_recv' else 'Sv'}" for r, key in runs
        ]
        bottoms = np.zeros(len(runs))
        for phase, name in phases:
            heights = np.array([1e3 * r[key][phase] for r, key in runs])
            ax.bar(range(len(runs)), heights, bottom=bottoms, label=name)
            bottoms += heights
        t_seq_ms = 1e3 * seq[(M, N)]["numpy"]
        ax.axhline(
            t_seq_ms, color="red", linestyle="--", label="последовательно (numpy)"
        )
        ax.set_xticks(range(len(runs)), labels, fontsize=7)
        ax.set_title(f"{M} x {N}: время по фазам")
        ax.set_ylabel("время, мс")
        ax.grid(True, axis="y", alpha=0.3)
    axes[1][0].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(REPORT / "speedup.png", dpi=130)
    plt.close(fig)


def save(rows, seq):
    with open(REPORT / "raw_timings.json", "w", encoding="utf-8") as f:
        sequential = {f"{m}x{n}": v for (m, n), v in seq.items()}
        json.dump({"sequential": sequential, "parallel": rows}, f, indent=2)

    header = ["M", "N", "p", "T_seq_loops", "T_seq_numpy", "version", "T_total"]
    header += ["distribute", "compute", "collect", "compute_only"]
    with open(REPORT / "performance.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            s = seq[(r["M"], r["N"])]
            for key, _, _ in VERSIONS:
                d = r[key]
                phases = [d[k] for k in ("total", "distribute", "compute", "collect")]
                w.writerow(
                    [r["M"], r["N"], r["p"], s["loops"], s["numpy"], key]
                    + phases
                    + [r["compute_only"]]
                )


def main():
    REPORT.mkdir(exist_ok=True)
    rows, seq = [], {}
    for M, N, repeats, loop_repeats in SIZES:
        seq[(M, N)] = s = sequential_times(M, N, loop_repeats)
        print(f"{M}x{N}: numpy = {s['numpy']:.6f} s, loops = {s['loops']:.4f} s")
        for p in PROCS:
            r = run_parallel(M, N, p, repeats)
            rows.append(r)
            sr, sv = r["send_recv"]["total"], r["scatterv"]["total"]
            print(f"  p={p}: send_recv = {sr:.6f} s, scatterv = {sv:.6f} s")
    save(rows, seq)
    plot(rows, seq)
    print(f"Saved to {REPORT}")


if __name__ == "__main__":
    main()
