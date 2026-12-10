# Задача 1. Мощность ветротурбины

Петров Тимофей, группа Б12-23ММ, st123067. Вариант 8.

[Отчёт](report.pdf) · [Исходный текст LaTeX](report.tex) · [Данные и описание каналов](data/source.md) · [Условие задания](https://ckpeiika.github.io/pages/ml-assignments.html#variant-8)

## Воспроизведение расчёта

Проверено в Python 3.14.6. Из корня распакованного проекта в PowerShell выполните

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -B scripts/analyze.py
.\.venv\Scripts\python -B scripts/check_channels.py
```

Файл `data/observations.csv` включён в архив. Скрипт `analyze.py` формирует таблицы в `results/` и рисунки в `figures/`. В `results/metrics.csv` приведены ошибки всех моделей, в `results/summary.json` — параметры разбиения, коэффициенты выбранной модели в исходных единицах и оценки по режимам. Скрипт `check_channels.py` воспроизводит сравнение электрической мощности и мощности на валу в рабочих интервалах.

Для повторной выгрузки исходных данных из Wind Data Hub выполните `.\.venv\Scripts\python scripts/prepare_data.py`. Для сборки отчёта из LaTeX используйте команду `tectonic report.tex`.
