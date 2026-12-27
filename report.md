# Отчет по лабораторной работе №2
# Коллективные операции MPI. Скалярное произведение и умножение транспонированной матрицы на вектор

## Сведения о студенте
**Семестр:** 
**Группа:** ПИН-м-о-26-1
**Дисциплина:** Параллельные вычисления
**Студент:** Хетагуров Тамерлан Аланович

## Цель работы
Закрепить навыки работы с коллективными операциями MPI (`Scatter`, `Gather`, `Reduce`, `Allreduce`). Реализовать параллельные алгоритмы для вычисления скалярного произведения векторов и умножения транспонированной матрицы на вектор. Подготовить компоненты для реализации метода сопряженных градиентов.


**Теоретическая часть (краткое содержание из лекции):**
1.  **Скалярное произведение:** Распараллеливается путем разбиения векторов на блоки, вычисления частичных скалярных произведений на каждом процессе и последующего суммирования этих частичных результатов с помощью операции `MPI.SUM` в функциях `Reduce` или `Allreduce`.
2.  **Умножение транспонированной матрицы на вектор:** Требует согласованного разбиения исходной матрицы `A` и вектора `x`. Каждый процесс умножает транспонированный свой блок матрицы `A_part.T` на свой блок вектора `x_part`. Результатом этой операции является вектор длины `N` на каждом процессе. Эти вектора затем поэлементно суммируются across всех процессов с помощью `MPI.Reduce` с операцией `MPI.SUM`.


#### Задача 1: Параллельное вычисление скалярного произведения
**Цель:** Напишите программу на Python с использованием `mpi4py`, которая вычисляет скалярное произведение двух одинаковых векторов (например, `a * a`).

**Код:**
```python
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
    M = 1000000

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
```

**Проверка:**
```bash
mpiexec -n 4 python src/parallel_addition.py
```

**Результаты:**
```bash
a·a, M=1000000, процессов=4
Блоки rcounts: [250000, 250000, 250000, 250000]
Последовательный результат : 3.333338333335000e+17  (t = 4.366000e-04 c)
MPI.Reduce  (вариант А)    : 3.333338333335000e+17  (t = 3.715000e-04 c)
MPI.Allreduce (вариант Б)  : 3.333338333335000e+17  (t = 4.380001e-05 c)
Абс. погрешность Reduce    : 6.400e+01
Отн. погрешность Reduce    : 1.920e-16
Абс. погрешность Allreduce : 6.400e+01
Локальное время (max): ~3.897000e-04 c, Scatter: ~2.765000e-03 c
Проверка: OK
```


#### Задача 2: Параллельное умножение транспонированной матрицы на вектор**
**Цель:** Напишите программу, которая вычисляет `b = A.T @ x`, где `A` – матрица размера `M x N`, `x` – вектор длины `M`.

**Код:**
```python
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
```

**Проверка:**
```bash
mpiexec -n 4 python src/matrix_vector_multiplication.py 
```

**Результаты:**
```bash
b = A.T @ x, A=100x200, procs=4
Row rcounts_m          : [25, 25, 25, 25]
Local time (max)       : 6.549997e-05 s
Reduce time            : 1.779000e-04 s
Sequential time        : 2.380001e-05 s
Max abs error          : 1.066e-14
Relative error         : 3.752e-16
First 5 elements of b  : [22.6715131  21.97134199 25.66920653 25.04487236 24.73455198]
First 5 of b_seq       : [22.6715131  21.97134199 25.66920653 25.04487236 24.73455198]
Check: OK
```


## Результаты выполнения

### Сводная таблица результатов
| Модуль | Задача | Статус | Ключевые наблюдения |
|--------|--------|--------|---------------------|
| 1 | 1 | ✅ Выполнено | Корректное вычисление и анализ результата |
| 1 | 2 | ✅ Выполнено | Корректная чтение данных, вычисление и анализ результата |


