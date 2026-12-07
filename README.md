# Лабораторная работа № 1

## Параллельное умножение матрицы на вектор с использованием MPI в Python

| | |
|---|---|
| Студент | Душин Александр Владимирович |
| Группа | ПИН-м-о-26-1 |
| Дисциплина | Параллельные вычисления |

Последовательная версия и две параллельные версии $b = A x$: на `Send`/`Recv` и на `Scatterv`/`Gatherv`.
Отчёт с описанием алгоритмов и замерами: [report.md](report.md).

## Установка

Windows (MPI ставится в виртуальное окружение пакетом Intel MPI `impi-rt` из `requirements-dev.txt`):

```bat
py -3.13 -m venv .venv
.venv\Scripts\pip install -r requirements.txt -r requirements-dev.txt
set PATH=%CD%\.venv\Library\bin;%CD%\.venv\Scripts;%PATH%
```

В PowerShell последняя строка выглядит так:

```powershell
$env:PATH = "$PWD\.venv\Library\bin;$PWD\.venv\Scripts;$env:PATH"
```

Linux / WSL2:

```bash
sudo apt install openmpi-bin libopenmpi-dev
python3 -m pip install -r requirements.txt -r requirements-dev.txt
```

## Запуск

Команды выполняются из каталога `lab1/`.

```bash
python src/sequential.py
mpiexec -n 4 python src/parallel_send_recv.py
mpiexec -n 4 python src/parallel_scatterv.py
```

Без аргументов программы читают пример из методички (матрица 5×3) из `data/`. Другой набор задаётся
параметром `--data-dir`, файл результата — `--output`
(по умолчанию `Results_sequential.dat` и `Results_parallel.dat` в текущем каталоге).
Каждая программа сама сверяет результат с `numpy.dot` и печатает `Check with numpy.dot: OK`.

Генерация других наборов (`--M` строк, `--N` столбцов, `--seed` для генератора):

```bash
python scripts/generate_data.py --M 7 --N 5 --out data/uneven_7x5
python scripts/generate_data.py --M 1000 --N 1000 --out data/big_1000x1000
mpiexec -n 4 python src/parallel_scatterv.py --data-dir data/uneven_7x5
mpiexec -n 8 python src/parallel_send_recv.py --data-dir data/big_1000x1000
```

Формат данных: `in.dat` — `N`, затем `M`; `AData.dat` — $M \cdot N$ чисел по строкам матрицы;
`xData.dat` — $N$ чисел.

## Проверки и замеры

```bash
flake8 src/ --max-line-length=120 && black --check src/ && mypy src/ --ignore-missing-imports
python scripts/benchmark.py
```

`benchmark.py` запускает `mpiexec` на 1, 2, 4 и 8 процессах (если `mpiexec` нет в `PATH`, путь к нему
задаётся переменной `MPIEXEC`) и перезаписывает `report/performance.csv`, `report/raw_timings.json`
и `report/speedup.png`. Прогон занимает несколько минут; на время замеров лучше закрыть тяжёлые программы.
Числа в `report.md` после этого нужно обновить вручную.
