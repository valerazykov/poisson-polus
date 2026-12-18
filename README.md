# Задача Дирихле для уравнения Пуассона

Суперкомпьютерное моделирование и технологии. Задание 1, вариант 1.

Зыков Валерий Павлович, группа 617.

[Отчёт с результатами расчётов на «Полюсе»](report.pdf)

В ветке `main` собраны все пять реализаций. Отдельные ветки соответствуют этапам работы.

| Реализация | Ветка | Программа |
|---|---|---|
| Последовательная | `sequential` | `bin/poisson_seq` |
| OpenMP | `openmp` | `bin/poisson_omp` |
| MPI | `mpi` | `bin/poisson_mpi` |
| MPI + OpenMP | `mpi-openmp` | `bin/poisson_hybrid` |
| MPI + CUDA | `mpi-cuda` | `bin/poisson_cuda` |

## Сборка на «Полюсе»

```bash
source /polusfs/setenv/setup.SMPI
export OMPI_CC=gcc OMPI_CXX=g++
make -B -j2 final CXX=g++ MPICXX=mpicxx ARCH=sm_60 HOST_COMP=mpicc
```

В `main` цель `final` собирает все версии, `cpu` — четыре версии для CPU, `cuda` — только MPI + CUDA.

## Примеры запуска через LSF

Из корневого каталога после настройки окружения и сборки можно отправить два задания на вычислительный узел.

```bash
bsub -q normal -n 1 -W 00:10 -o seq.%J.out \
  "$PWD/bin/poisson_seq" --m 80 --n 80

bsub -q normal -n 2 -W 00:10 -R 'span[hosts=1]' -gpu 'num=2:mode=exclusive_process' -o gpu.%J.out \
  mpiexec -n 2 "$PWD/bin/poisson_cuda" --m 80 --n 80
```

Параметры `--m` и `--n` задают число интервалов по осям. Для OpenMP число потоков на процесс задаётся через `--threads`. В версии MPI + CUDA каждому процессу нужна отдельная видеокарта.

По умолчанию расчёт идёт до сходимости. Для замера времени на больших сетках использовались `--m 6400 --n 9600 --fixed-iters 64` и `--m 12800 --n 19200 --fixed-iters 20`.
В выводе программы `solve_seconds` обозначает время решения системы, `total_seconds` — полное время, `timing` содержит разбивку по этапам в секундах.
