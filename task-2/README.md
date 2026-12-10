# Задача 2. Радарные отражения от ионосферы

Петров Тимофей, группа Б12-23ММ, st123067. Вариант 13. [Отчёт](report.pdf) · [Условие задания](https://ckpeiika.github.io/pages/ml-assignments.html#problem2-variant-13)

## Установка

Расчёт проверен в Python 3.14.6. Для сборки PDF требуется Tectonic 0.17 в PATH. При первой сборке Tectonic загружает недостающие пакеты TeX. В Windows используются Times New Roman и Consolas, в Linux предусмотрены Liberation Serif и DejaVu Sans Mono. [Tectonic](https://tectonic-typesetting.github.io/en-US/)

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
```

## Полная сборка

Из корня распакованного архива выполните одну команду.

```powershell
.\.venv\Scripts\python build.py
```

Скрипт читает исходную таблицу, строит график данных, формирует разбиения, выполняет вложенную настройку классификаторов и контрольные опыты с деревьями. По расчётным данным создаются каталоги `results/`, `figures/`, исходный текст `report.tex` и итоговый `report.pdf`. Все четыре результата можно заново получить из `data/`, `scripts/`, `report_template.tex.j2` и `build.py`. Начальное состояние для разбиений равно 123067.

Файл `results/split.csv` задаёт номера строк исходной таблицы и принадлежность к выборке. В `results/cv_scores.csv` сохранены оценки по каждому внешнему разбиению. В `results/test_scores.csv` приведены баллы и решения всех семи моделей для каждого объекта теста.

## Источник данных

Sigillito V., Wing S., Hutton L., Baker K. *Ionosphere*. UCI Machine Learning Repository, 1989. Лицензия CC BY 4.0. Файлы `ionosphere.data` и `ionosphere.names` включены в исходном виде. SHA-256 таблицы — `46d52186b84e20be52918adb93e8fb9926b34795ff7504c24350ae0616a04bbd`. Контрольная сумма проверяется в начале каждой сборки. [Карточка набора](https://doi.org/10.24432/C5W01B) · [Исходный архив](https://archive.ics.uci.edu/static/public/52/ionosphere.zip) · [Лицензия](https://creativecommons.org/licenses/by/4.0/)
