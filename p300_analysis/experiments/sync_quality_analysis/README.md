# Качество синхронизации EEG и JSON

Анализ оценивает сопоставление триггеров `In\ 8` из BDF с событиями
`Reference` и `Test` из `timestamps.json`.

Для записей из `SUBJECTS`:

```bash
python p300_analysis/experiments/sync_quality_analysis/main.py
```

Для всех записей одного центра:

```bash
python p300_analysis/experiments/sync_quality_analysis/main.py --center 1
```

Для отдельной записи:

```bash
python p300_analysis/experiments/sync_quality_analysis/main.py --recording 1:2026_08_17
```

Результаты сохраняются в
`p300_analysis/experiments/sync_quality_analysis/results/<центр>_center/`:

- `summary.csv` — итоговые показатели записей центра;
- `<запись>/sync_quality.png` — гистограмма временных расхождений и сводка;
- `<запись>/clock_regression.png` — время JSON от времени EEG, линейная
  регрессия и остатки модели во времени;
- `<запись>/matched_events.csv` — все найденные пары и их ошибки;
- `<запись>/unmatched_events.csv` — несопоставленные события до, внутри и
  после сопоставленного участка.

На графике приводятся абсолютные количества сопоставленных событий, медиана,
95-й процентиль и максимум абсолютной ошибки времени. Границы допуска равны
±50 мс. Для скорости часов выводятся коэффициент `a`, `a − 1`, дрейф в ppm и
его эквивалент в миллисекундах за час. Постоянный сдвиг `b` не оценивается.
