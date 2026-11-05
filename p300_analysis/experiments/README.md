# Дополнительные исследования

Основной анализ ранних VEP — в [p300_analysis/](../README.md).
Здесь — отдельные исследования. Они используют модули и `config.py` основного
анализа и сохраняют результаты в `p300_analysis/results/`. Запуск — из корня
репозитория, например `python p300_analysis/experiments/vep_components/main.py --center 0`.

| Папка | Содержимое |
|---|---|
| [de_recalculation/](de_recalculation/README.md) | Пересчёт CIE XYZ → CAM16-UCS → Huang 2015; таблица dE, которую читает основной анализ |
| [subject_analysis/](subject_analysis/README.md) | Предварительные графики и таблицы отдельного испытуемого |
| [epoch_count_analysis/](epoch_count_analysis/README.md) | SNR и корреляции показателей VEP от числа эпох на человека |
| [sync_quality_analysis/](sync_quality_analysis/README.md) | Метрики сопоставления EEG-триггеров и JSON-событий |
| [vep_components/](vep_components/README.md) | Описательный поиск общих компонентов VEP по времени, полярности и топографии |
| [p300_primary_research/](p300_primary_research/README.md) | Архив: первоначальные версии анализа, P300, TRCA, ICA, xDAWN |
| `ssvep_12_03_2026/` | Архив: скрипты и ноутбуки анализа SSVEP |
| `train_task/` | Архив: эксперименты с CCA, выбором каналов и временных окон |

Архивные скрипты не адаптировались к новой структуре и могут содержать
абсолютные пути.
