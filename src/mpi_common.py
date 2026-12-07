"""Общие части параллельных версий."""

import argparse

import numpy as np
from mpi4py import MPI

try:
    from sequential import read_input, write_vector
except ImportError:
    from .sequential import read_input, write_vector


def auxiliary_arrays_determination(M, numprocs):
    if M < 0 or numprocs < 1:
        raise ValueError("нужно M >= 0 и numprocs >= 1")
    ave, res = divmod(M, numprocs)
    rcounts = np.empty(numprocs, dtype=np.int32)
    displs = np.empty(numprocs, dtype=np.int32)
    displs[0] = 0
    for k in range(numprocs):
        rcounts[k] = ave + 1 if k < res else ave
        if k > 0:
            displs[k] = displs[k - 1] + rcounts[k - 1]
    return rcounts, displs


def broadcast_sizes(comm, A):
    sizes = np.zeros(2, dtype=np.int64)
    if comm.Get_rank() == 0:
        sizes[:] = A.shape
    comm.Bcast([sizes, MPI.INT64_T], root=0)
    return int(sizes[0]), int(sizes[1])


def broadcast_vector(comm, x, N):
    if comm.Get_rank() != 0:
        x = np.empty(N, dtype=np.float64)
    comm.Bcast([x, MPI.DOUBLE], root=0)
    return x


def load_on_root(comm, data_dir):
    A = x = None
    error = None
    if comm.Get_rank() == 0:
        try:
            A, x = read_input(data_dir)
        except (OSError, ValueError) as exc:
            error = str(exc)
    # Без этой рассылки остальные процессы зависли бы в ожидании Bcast от упавшего процесса 0.
    error = comm.bcast(error, root=0)
    if error is not None:
        if comm.Get_rank() == 0:
            print(f"Input error: {error}", flush=True)
        raise SystemExit(1)
    return A, x


def run(multiply, description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--data-dir", default="data", help="каталог с in.dat, AData.dat, xData.dat"
    )
    parser.add_argument("--output", default="Results_parallel.dat")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    A, x = load_on_root(comm, args.data_dir)

    comm.Barrier()
    t0 = MPI.Wtime()
    b, phases = multiply(comm, A, x)
    elapsed = comm.reduce(MPI.Wtime() - t0, op=MPI.MAX, root=0)
    phases = {name: comm.reduce(t, op=MPI.MAX, root=0) for name, t in phases.items()}

    if rank == 0:
        write_vector(args.output, b)
        ok = np.allclose(b, np.dot(A, x), rtol=1e-12, atol=1e-12)
        M, N = A.shape
        print(f"M = {M}, N = {N}, processes = {numprocs}")
        print(
            "Phases (max over ranks): "
            + ", ".join(f"{k} = {v:.6f} s" for k, v in phases.items())
        )
        print(f"Execution time: {elapsed:.6f} seconds")
        print(f"Check with numpy.dot: {'OK' if ok else 'MISMATCH'}")
        print(f"Result written to {args.output}")
