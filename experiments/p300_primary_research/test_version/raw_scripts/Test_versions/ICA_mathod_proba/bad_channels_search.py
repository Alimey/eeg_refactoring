import mne
import numpy as np
from pathlib import Path
import json
import pandas as pd
from mne_icalabel import label_components


#

TARGET_CENTER = 0
TARGET_PERSON = 4
CHANNEL_SET_ID = 5 # от 1 до 6

BASE_DATA_DIR = Path(f'data/center_{TARGET_CENTER}')

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

# Имена каналов вместо индексов
ZONES = {
    'Frontal Pole': ['Fp1', 'Fp2', 'Fpz'],
    'Frontal': ['F3', 'F4', 'Fz', 'F7', 'F8', 'FC1', 'FC2', 'FC5', 'FC6', 'Cz'],
    'Temporal': ['T7', 'T8', 'P7', 'P8', 'TP9', 'TP10'],
    'Central': ['C3', 'C4', 'C1', 'C2', 'CP1', 'CP2'],
    'Parietal': ['P3', 'P4', 'Pz', 'P1', 'P2', 'CP3', 'CP4', 'CPz', 'PO3', 'PO4'],
    'Occipital': ['O1', 'Oz', 'O2']
}

CHANNEL_SETS = [
    [],
    ZONES['Occipital'],
    ZONES['Occipital'] + ZONES['Parietal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'] + ZONES['Frontal'],
    ZONES['Occipital'] + ZONES['Parietal'] + ZONES['Central'] + ZONES['Temporal'] + ZONES['Frontal'] + ZONES['Frontal Pole']
]

BAD_CHANNELS = {
    '2026_07_24': [],
    '2026_07_31_1': ['C4']
}

FILE_NAMES = {
    'EEG': 'rec.bdf',
    'contrasts': 'P300_measured_contrasts.csv',
    'timestamps': 'timestamps.json'
}

SELECTED_CHANNELS = CHANNEL_SETS[CHANNEL_SET_ID]

#

def person_process(folder_name):
    """Обработка данных от 1 человека с помощью ICA"""

    input_folder = BASE_DATA_DIR / folder_name
    eeg_path = input_folder / FILE_NAMES["EEG"]

    # Загрузка и фильтрация ЭЭГ
    raw = mne.io.read_raw_bdf(eeg_path, preload=True)
    raw.set_montage("standard_1020", match_case=False, on_missing="warn")

    # Выбор bads
    raw.info["bads"] = []
    raw.interpolate_bads()

    # eeg_reference
    raw.set_eeg_reference(ref_channels="average", projection=False)

    # 1. Полосовая фильтрация (2-30 Гц) — необходима для корректного обучения ICA
    raw.filter(2.0, 30.0)

    # ==================== ВСТАВКА ICA (НАЧАЛО) ====================
    # ЗАЧЕМ: Разделяем сигнал на компоненты и удаляем артефакты (мигание, мышцы)

    # Шаг А: Инициализация ICA
    # n_components берется равным числу каналов (или меньше, если каналов очень много)
    ica = mne.preprocessing.ICA(
        n_components=20, method="fastica", random_state=42
    )

    # Шаг Б: Обучение ICA на непрерывном отфильтрованном сигнале
    ica.fit(raw)

    # Шаг В: Выбор компонентов-артефактов для удаления
    # Опция 1 (Интерактивная): Визуально посмотреть компоненты и занулить плохие
    ica.plot_components(extrapolate='local')

    # Опция 2 (Автоматическая/Зафиксированная): Если вы уже знаете индексы артефактов
    # Например, исключаем компоненты 0 и 1:
    

    # Шаг Г: Применение чистки к raw-данным
    # Сигнал пересчитывается с исключением зануленных компонентов
    ica.apply(raw)


person = DATA_FOLDERS_DICT[TARGET_CENTER][TARGET_PERSON]

person_process(person)