#!/usr/bin/env python3

from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def load_data(rank):
    """На rank 0 читает in.dat, AData.dat, xData.dat."""
    if rank == 0:
        with open("data/in.dat", "r") as f:
            parts = f.read().split()
            M, N = int(parts[0]), int(parts[1])

        A = np.loadtxt("data/AData.dat", dtype=np.float64)
        A = A.reshape((M, N), order="C")

        x = np.loadtxt("data/xData.dat", dtype=np.float64).reshape((M,))
    else:
        M = N = None
        A = x = None
    return M, N, A, x


def compute_partition(M, N, size):
    """Разбиение строк M по процессам + расчёт rcounts/displs для A и x."""
    base = M // size
    rem = M % size

    rcounts_m = np.array([base + (1 if i < rem else 0) for i in range(size)],
                         dtype=np.int32)
    displs_m = np.zeros(size, dtype=np.int32)
    if size > 1:
        displs_m[1:] = np.cumsum(rcounts_m)[:-1]

    rcounts_A = (rcounts_m * N).astype(np.int32)
    displs_A = (displs_m * N).astype(np.int32)

    return rcounts_m, displs_m, rcounts_A, displs_A


def scatter_data(A, x, rcounts_m, displs_m, rcounts_A, displs_A, rank):
    """Рассылает блоки A и x по процессам."""
    local_M = int(rcounts_m[rank])

    A_part = np.empty((local_M, N), dtype=np.float64)
    if local_M > 0:
        comm.Scatterv([A, rcounts_A, displs_A, MPI.DOUBLE],
                      [A_part, local_M * N, MPI.DOUBLE], root=0)

    x_part = np.empty(local_M, dtype=np.float64)
    comm.Scatterv([x, rcounts_m, displs_m, MPI.DOUBLE],
                  [x_part, local_M, MPI.DOUBLE], root=0)

    return A_part, x_part, local_M


def local_matvecT(A_part, x_part, local_M, N):
    """Локальное умножение A_part.T @ x_part + замер времени."""
    comm.Barrier()
    t0 = MPI.Wtime()
    if local_M > 0:
        b_temp = A_part.T @ x_part
    else:
        b_temp = np.zeros(N, dtype=np.float64)
    t_local = MPI.Wtime() - t0
    return b_temp, t_local


def reduce_vector(b_temp, N):
    """Поэлементная сумма b_temp across-процессов через MPI.Reduce(SUM)."""
    b = np.empty(N, dtype=np.float64) if rank == 0 else np.empty(0, dtype=np.float64)

    comm.Barrier()
    t0 = MPI.Wtime()
    comm.Reduce([b_temp, N, MPI.DOUBLE],
                [b if rank == 0 else None, N, MPI.DOUBLE],
                op=MPI.SUM, root=0)
    t_reduce = MPI.Wtime() - t0
    return b, t_reduce


def verify(A, x, b):
    """Последовательный расчёт b_seq, сравнение с параллельным."""
    t0 = MPI.Wtime()
    b_seq = A.T @ x
    t_seq = MPI.Wtime() - t0

    err = float(np.max(np.abs(b_seq - b)))
    scale = float(np.max(np.abs(b_seq))) if np.max(np.abs(b_seq)) != 0 else 1.0
    ok = (err / scale) < 1e-10
    return b_seq, t_seq, err, scale, ok


def print_report(M, N, size, rcounts_m, t_local, t_reduce, t_seq,
                 err, scale, b, b_seq, ok):
    """Печать итогового отчёта на rank 0."""
    print(f"b = A.T @ x, A={M}x{N}, procs={size}")
    print(f"Row rcounts_m          : {rcounts_m.tolist()}")
    print(f"Local time (max)       : {t_local:.6e} s")
    print(f"Reduce time            : {t_reduce:.6e} s")
    print(f"Sequential time        : {t_seq:.6e} s")
    print(f"Max abs error          : {err:.3e}")
    print(f"Relative error         : {err/scale:.3e}")
    print(f"First 5 elements of b  : {b[:5]}")
    print(f"First 5 of b_seq       : {b_seq[:5]}")
    print(f"Check: {'OK' if ok else 'FAIL'}")


def main():
    global N

    M, N, A, x = load_data(rank)
    M, N = comm.bcast((M, N), root=0)
    rcounts_m, displs_m, rcounts_A, displs_A = compute_partition(M, N, size)
    A_part, x_part, local_M = scatter_data(
        A, x, rcounts_m, displs_m, rcounts_A, displs_A, rank
    )
    b_temp, t_local = local_matvecT(A_part, x_part, local_M, N)
    b, t_reduce = reduce_vector(b_temp, N)

    if rank == 0:
        b_seq, t_seq, err, scale, ok = verify(A, x, b)
        print_report(M, N, size, rcounts_m, t_local, t_reduce, t_seq,
                     err, scale, b, b_seq, ok)


if __name__ == "__main__":
    main()