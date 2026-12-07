#!/usr/bin/env python3
"""
Параллельное умножение матрицы на вектор через Send/Recv.

Запуск: mpiexec -n 4 python src/parallel_send_recv.py [--data-dir data]
"""

import numpy as np
from mpi4py import MPI

try:
    from mpi_common import (
        auxiliary_arrays_determination,
        broadcast_sizes,
        broadcast_vector,
        run,
    )
    from sequential import read_params
except ImportError:
    from .mpi_common import (
        auxiliary_arrays_determination,
        broadcast_sizes,
        broadcast_vector,
        run,
    )
    from .sequential import read_params

__all__ = [
    "read_params",
    "auxiliary_arrays_determination",
    "parallel_mat_vec_mult",
    "main",
]

TAG_MATRIX = 1
TAG_RESULT = 2


def parallel_mat_vec_mult(comm, A=None, x=None):
    """A и x нужны только на процессе 0; b возвращается только на нём. Результат: (b, phases)."""
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    t0 = MPI.Wtime()
    M, N = broadcast_sizes(comm, A)
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    n0 = rcounts[0]

    if rank == 0:
        for k in range(1, numprocs):
            first, last = displs[k], displs[k] + rcounts[k]
            comm.Send([A[first:last], MPI.DOUBLE], dest=k, tag=TAG_MATRIX)
        A_part = A[:n0]
    else:
        A_part = np.empty((rcounts[rank], N), dtype=np.float64)
        comm.Recv([A_part, MPI.DOUBLE], source=0, tag=TAG_MATRIX)

    x = broadcast_vector(comm, x, N)
    t1 = MPI.Wtime()

    b_part = np.dot(A_part, x)
    t2 = MPI.Wtime()

    b = None
    if rank == 0:
        b = np.empty(M, dtype=np.float64)
        b[:n0] = b_part
        status = MPI.Status()
        for _ in range(numprocs - 1):
            comm.Probe(source=MPI.ANY_SOURCE, tag=TAG_RESULT, status=status)
            src = status.Get_source()
            first, last = displs[src], displs[src] + rcounts[src]
            comm.Recv([b[first:last], MPI.DOUBLE], source=src, tag=TAG_RESULT)
    else:
        comm.Send([b_part, MPI.DOUBLE], dest=0, tag=TAG_RESULT)
    t3 = MPI.Wtime()

    return b, {"distribute": t1 - t0, "compute": t2 - t1, "collect": t3 - t2}


def main():
    run(parallel_mat_vec_mult, "Параллельное умножение матрицы на вектор (Send/Recv)")


if __name__ == "__main__":
    main()
