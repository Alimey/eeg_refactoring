# Дополнительные исследования

Основной анализ ранних VEP — в [p300_analysis/](../README.md).
Каждое новое исследование размещается в отдельной подпапке `experiments/`.
Исследования используют модули и `config.py` основного
анализа, а результаты сохраняют в собственную папку `results/` внутри
папки эксперимента. В общей `p300_analysis/results/` — только основной анализ. Запуск — из корня
репозитория, например `python p300_analysis/experiments/vep_components/main.py --center 0`.

Настройки каждого исследования — в его `settings.py`. Там же быстро задаются
испытуемые и режим переходов только для этого исследования:

```python
SUBJECTS = [(0, 0), (0, 3)]     # None — как в config.SUBJECTS
EPOCH_TRANSITION = "to_test"    # None — как в config.EPOCH_TRANSITION
```

Личные значения, которые не должны попадать в Git, кладите в
`settings_local.py` рядом с `settings.py` (пример — `settings_local.example.py`).

Остальные общие параметры — компоненты xDAWN, окна пиков, нормировка —
берутся из `config.py` основного анализа. В `sync_quality_analysis` режима
переходов нет: он проверяет все исходные метки. Ключ `--center` у исследований,
где он есть, по-прежнему обрабатывает все записи центра вместо `SUBJECTS`.
Файл назван `settings.py`, а не `config.py`, чтобы не путать его с `config.py`
основного анализа, который импортируют все исследования.

| Папка | Содержимое |
|---|---|
| [de_recalculation/](de_recalculation/README.md) | Пересчёт CIE XYZ → CAM16-UCS → Huang 2015; таблица dE, которую читает основной анализ |
| [subject_analysis/](subject_analysis/README.md) | Предварительные графики и таблицы отдельного испытуемого |
| [blink_detection/](blink_detection/README.md) | Автоматический поиск морганий, подсчёт затронутых эпох и лёгкий просмотр лент ЭЭГ |
| [counting_accuracy/](counting_accuracy/README.md) | Коэффициент близости подсчётов к правильным, доля точных ответов и величина ошибок по answers.json |
| [color_distance/](color_distance/README.md) | 40 средних по людям амплитуд N145 (центр × направление × контраст) против dE CAM16-UCS и их корреляция |
| [stress_analysis/](stress_analysis/README.md) | STRESS, Пирсон и Спирмен для ΔE и средних амплитуд по условиям; возможен расчёт из таблицы color_distance без EEG |
| [stress_time_analysis/](stress_time_analysis/README.md) | Групповой STRESS от времени предъявлений цветовой пары на человека; длительности из timestamps.json |
| [interobserver_stress/](interobserver_stress/README.md) | Межнаблюдательский STRESS: амплитуды человека против среднего остальных, от суммарного времени на цветовую пару |
| [contrast_measures/](contrast_measures/README.md) | Амплитуды P100 и N145 от контраста яркости и колбочкового контраста |
| [epoch_count_analysis/](epoch_count_analysis/README.md) | SNR и корреляции показателей VEP от числа эпох на человека |
| [sync_quality_analysis/](sync_quality_analysis/README.md) | Метрики сопоставления EEG-триггеров и JSON-событий |
| [transition_comparison/](transition_comparison/README.md) | VEP при переходах Reference → Test и Test → Reference на одном холсте с пиками P100 и N145 |
| [alpha_phase/](alpha_phase/README.md) | Сравнение амплитуды P1 на пике и во впадине затылочной альфы |
| [vep_components/](vep_components/README.md) | Описательный поиск общих компонентов VEP по времени, полярности и топографии |
| [direction_lda/](direction_lda/README.md) | Классификация четырёх цветовых направлений по трём пикам на средних сигналах из 10 эпох |
| [center_direction_lda/](center_direction_lda/README.md) | Общая LDA центра по нормализованным амплитудам, 20 условий на человека |
| [p300_primary_research/](p300_primary_research/README.md) | Архив: первоначальные версии анализа, P300, TRCA, ICA, xDAWN |

Архивные скрипты не адаптировались к новой структуре и могут содержать
абсолютные пути.
