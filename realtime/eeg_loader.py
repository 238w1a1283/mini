import numpy as np

from preprocessing.filtering import (
    load_raw_cnt,
    apply_preprocessing
)

from preprocessing.normalization import zscore_normalize


def load_eeg(cnt_file):

    raw = load_raw_cnt(cnt_file)

    # Keep only first 10 seconds
    raw.crop(tmin=0, tmax=10)

    bad_channels = ["VEO", "HEO", "EKG", "EMG"]

    existing = [c for c in bad_channels if c in raw.ch_names]

    raw.drop_channels(existing)

    raw = apply_preprocessing(raw)

    eeg = raw.get_data()

    eeg = zscore_normalize(eeg)

    return eeg