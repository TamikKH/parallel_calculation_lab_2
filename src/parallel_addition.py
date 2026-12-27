#!/usr/bin/env python3

from mpi4py import MPI
import numpy as np

comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()


def compute_partition(M, size):
    """Разбивает M элементов на size блоков (учёт неделимости)."""
    base = M // size
    rem = M % size
    rcounts = np.array([base + (1 if i < rem else 0) for i in range(size)],
                       dtype=np.int32)
    displs = np.zeros(size, dtype=np.int32)
    if size > 1:
        displs[1:] = np.cumsum(rcounts)[:-1]
    return rcounts, displs


def generate_vector(M, rank):
    """На rank 0 создаёт a = [1, 2, ..., M] и считает seq_dot + время."""
    if rank == 0:
        a = np.arange(1, M + 1, dtype=np.float64)
        t0 = MPI.Wtime()
        seq_dot = float(np.dot(a, a))
        t_seq = MPI.Wtime() - t0
    else:
        a = np.empty(0, dtype=np.float64)
        seq_dot = None
        t_seq = None
    return a, seq_dot, t_seq


def scatter_vector(a, rcounts, displs, rank):
    """Рассылает блоки вектора a по процессам, возвращает локальную часть и время."""
    local_M = int(rcounts[rank])
    a_part = np.empty(local_M, dtype=np.float64)

    comm.Barrier()
    t0 = MPI.Wtime()
    comm.Scatterv([a, rcounts, displs, MPI.DOUBLE],
                  [a_part, local_M, MPI.DOUBLE], root=0)
    t_scatter = MPI.Wtime() - t0
    return a_part, t_scatter


def local_dot_product(a_part):
    """Локальное скалярное произведение блока на себя + время."""
    comm.Barrier()
    t0 = MPI.Wtime()
    local_dot = float(np.dot(a_part, a_part))
    t_local = MPI.Wtime() - t0
    return local_dot, t_local


def parallel_reduce(local_dot):
    """Вариант А: MPI.Reduce с MPI.SUM (результат на root)."""
    comm.Barrier()
    t0 = MPI.Wtime()
    par_reduce = comm.reduce(local_dot, op=MPI.SUM, root=0)
    t_reduce = MPI.Wtime() - t0
    return par_reduce, t_reduce


def parallel_allreduce(local_dot):
    """Вариант Б: MPI.Allreduce с MPI.SUM (результат на всех процессах)."""
    comm.Barrier()
    t0 = MPI.Wtime()
    par_allreduce = comm.allreduce(local_dot, op=MPI.SUM)
    t_allreduce = MPI.Wtime() - t0
    return par_allreduce, t_allreduce


def verify(seq_dot, par_reduce, par_allreduce):
    """Сравнение параллельных результатов с последовательным."""
    err_red = abs(seq_dot - par_reduce)
    err_all = abs(seq_dot - par_allreduce)
    denom = abs(seq_dot) if seq_dot != 0 else 1.0
    ok = (err_red / denom < 1e-12) and (err_all / denom < 1e-12)
    return err_red, err_all, denom, ok


def print_report(M, size, rcounts, seq_dot, t_seq,
                 par_reduce, t_reduce, par_allreduce, t_allreduce,
                 err_red, err_all, denom, ok, t_local, t_scatter):
    """Печать итогового отчёта на rank 0."""
    print(f"a·a, M={M}, процессов={size}")
    print(f"Блоки rcounts: {rcounts.tolist()}")
    print(f"Последовательный результат : {seq_dot:.15e}  (t = {t_seq:.6e} c)")
    print(f"MPI.Reduce  (вариант А)    : {par_reduce:.15e}  (t = {t_reduce:.6e} c)")
    print(f"MPI.Allreduce (вариант Б)  : {par_allreduce:.15e}  (t = {t_allreduce:.6e} c)")
    print(f"Абс. погрешность Reduce    : {err_red:.3e}")
    print(f"Отн. погрешность Reduce    : {err_red/denom:.3e}")
    print(f"Абс. погрешность Allreduce : {err_all:.3e}")
    print(f"Локальное время (max): ~{t_local:.6e} c, Scatter: ~{t_scatter:.6e} c")
    print(f"Проверка: {'OK' if ok else 'FAIL'}")


def main():
    M = 1_000_000

    rcounts, displs = compute_partition(M, size)
    a, seq_dot, t_seq = generate_vector(M, rank)
    a_part, t_scatter = scatter_vector(a, rcounts, displs, rank)
    local_dot, t_local = local_dot_product(a_part)
    par_reduce, t_reduce = parallel_reduce(local_dot)
    par_allreduce, t_allreduce = parallel_allreduce(local_dot)

    if rank == 0:
        err_red, err_all, denom, ok = verify(seq_dot, par_reduce, par_allreduce)
        print_report(M, size, rcounts, seq_dot, t_seq,
                     par_reduce, t_reduce, par_allreduce, t_allreduce,
                     err_red, err_all, denom, ok, t_local, t_scatter)


if __name__ == "__main__":
    main()