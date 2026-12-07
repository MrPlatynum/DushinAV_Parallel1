#!/usr/bin/env python3
"""
Параллельное умножение матрицы на вектор через Scatterv/Gatherv.

Запуск: mpiexec -n 4 python src/parallel_scatterv.py [--data-dir data]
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


def parallel_mat_vec_mult(comm, A=None, x=None):
    """A и x нужны только на процессе 0; b возвращается только на нём. Результат: (b, phases)."""
    rank = comm.Get_rank()
    numprocs = comm.Get_size()

    t0 = MPI.Wtime()
    M, N = broadcast_sizes(comm, A)
    rcounts, displs = auxiliary_arrays_determination(M, numprocs)
    n0 = rcounts[0]

    # Scatterv считает в элементах, а не в строках, поэтому counts и displs умножаются на N.
    if rank == 0:
        comm.Scatterv([A, rcounts * N, displs * N, MPI.DOUBLE], MPI.IN_PLACE, root=0)
        A_part = A[:n0]
    else:
        A_part = np.empty((rcounts[rank], N), dtype=np.float64)
        comm.Scatterv(None, [A_part, MPI.DOUBLE], root=0)

    x = broadcast_vector(comm, x, N)
    t1 = MPI.Wtime()

    b_part = np.dot(A_part, x)
    t2 = MPI.Wtime()

    b = None
    if rank == 0:
        b = np.empty(M, dtype=np.float64)
        b[:n0] = b_part
        comm.Gatherv(MPI.IN_PLACE, [b, rcounts, displs, MPI.DOUBLE], root=0)
    else:
        comm.Gatherv([b_part, MPI.DOUBLE], None, root=0)
    t3 = MPI.Wtime()

    return b, {"distribute": t1 - t0, "compute": t2 - t1, "collect": t3 - t2}


def main():
    run(
        parallel_mat_vec_mult,
        "Параллельное умножение матрицы на вектор (Scatterv/Gatherv)",
    )


if __name__ == "__main__":
    main()
