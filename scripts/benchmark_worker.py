#!/usr/bin/env python3
"""Замер при P процессах: mpiexec -n P python scripts/benchmark_worker.py M N REPEATS"""

import json
import sys
from pathlib import Path

import numpy as np
from mpi4py import MPI

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from mpi_common import auxiliary_arrays_determination  # noqa: E402
import parallel_scatterv  # noqa: E402
import parallel_send_recv  # noqa: E402

VERSIONS = {"send_recv": parallel_send_recv, "scatterv": parallel_scatterv}
WARMUP = 3


def measure(comm, func, A, x, repeats):
    # Медиана по повторам от максимума по процессам.
    totals, phases_all = [], []
    for it in range(WARMUP + repeats):
        comm.Barrier()
        t0 = MPI.Wtime()
        b, phases = func(comm, A, x)
        local = [MPI.Wtime() - t0]
        local += [phases[k] for k in ("distribute", "compute", "collect")]
        worst = np.empty(4)
        comm.Reduce(np.array(local), worst, op=MPI.MAX, root=0)
        if it >= WARMUP:
            totals.append(worst[0])
            phases_all.append(worst[1:])
    if comm.Get_rank() != 0:
        return None
    assert np.allclose(b, A @ x, rtol=1e-12, atol=1e-12)
    med = np.median(np.array(phases_all), axis=0)
    return {
        "total": float(np.median(totals)),
        "distribute": float(med[0]),
        "compute": float(med[1]),
        "collect": float(med[2]),
    }


def measure_compute_only(comm, M, N, repeats):
    # Полосы A создаются сразу на своих процессах, рассылки нет.
    rank = comm.Get_rank()
    rcounts, _ = auxiliary_arrays_determination(M, comm.Get_size())
    rng = np.random.default_rng(rank)
    A_part = rng.random((rcounts[rank], N))
    x = rng.random(N)
    np.dot(A_part, x)
    times = []
    for _ in range(repeats):
        comm.Barrier()
        t0 = MPI.Wtime()
        np.dot(A_part, x)
        times.append(comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0))
    return float(np.median(times)) if rank == 0 else None


def main():
    M, N, repeats = map(int, sys.argv[1:4])
    comm = MPI.COMM_WORLD
    A = x = None
    if comm.Get_rank() == 0:
        rng = np.random.default_rng(42)
        A = rng.random((M, N))
        x = rng.random(N)
    result = {
        name: measure(comm, mod.parallel_mat_vec_mult, A, x, repeats)
        for name, mod in VERSIONS.items()
    }
    compute_only = measure_compute_only(comm, M, N, repeats)
    if comm.Get_rank() == 0:
        row = {"M": M, "N": N, "p": comm.Get_size(), **result}
        row["compute_only"] = compute_only
        print(json.dumps(row))


if __name__ == "__main__":
    main()
