# Пересчёт цветового различия ΔE

Скрипт читает измеренные координаты XYZ из файлов `data/center_*/*/P300_measured_contrasts.csv`. Он переводит опорный и тестовые цвета в CAM16-UCS, вычисляет расстояние между ними и применяет поправку Huang 2015. Для записи каждого цвета сохраняются оба значения ΔE.

```bash
python -m pip install -r experiments/de_recalculation/requirements.txt
python experiments/de_recalculation/recalculate.py
```

Таблица `tables/contrasts_cam16_huang2015.csv` содержит координаты цветов и результаты по записям, направлениям и уровням контраста. В `tables/calculation_metadata.json` записаны параметры расчёта. Основной анализ читает готовую таблицу для графиков и корреляций. После обновления исходных измерений её нужно пересчитать.

Пути задаются в `settings.py` или аргументами `--data-dir` и `--output-dir`.
