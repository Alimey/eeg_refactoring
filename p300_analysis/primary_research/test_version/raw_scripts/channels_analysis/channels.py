import p300_analysis.test_version.scripts.training.trca_train_general as ch_src

import mne
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.cross_decomposition import CCA
from scipy.signal import welch

import pickle
import json

#####################
# Старые куски кода #
#####################

zones_dict = {
    'Frontal Pole': [0, 1, 2],
    'Frontal': [3, 4, 5, 6, 7, 8, 9, 10, 11, 12],
    'Temporal': [13, 17, 18, 22, 23, 27],
    'Central': [14, 15, 16, 19, 20, 21],
    'Parietal': [24, 25, 26, 28, 29, 30, 31, 32, 33, 37],
    'Occipital': [34, 35, 36]
}

######################################
# Новый код, анализ удаления каналов #
######################################

src = 'C:/Users/Alimey/Desktop/programming/IPPI/alina_branch_repo/eeg_color_vision/p300_analysis/data/2026_07_31_1'
save_src = 'C:/Users/Alimey/Desktop/programming/IPPI/alina_branch_repo/eeg_color_vision/p300_analysis/trca_trained_model_data/channels_deletion/2026_07_31_1'
filename = '/trca_model_channels_'

ch_list = []
it = 0

for key, value in list(zones_dict.items())[::-1]:
    it += 1
    ch_list += value

    ch_src.main_process(ch_list, src, save_src + filename + f'{it}' + '.npz')
