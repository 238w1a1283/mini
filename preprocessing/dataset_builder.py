import os
import numpy as np
import scipy.io
from tqdm import tqdm

from preprocessing.filtering import load_raw_cnt, apply_preprocessing
from preprocessing.windowing import sliding_window
from preprocessing.normalization import zscore_normalize


DATASET_PATH = r"C:\Users\Asus\OneDrive\Desktop\datasets"
WINDOW_SIZE = 500
STEP_SIZE = 50


def build_brain_switch_dataset(subject_list):

    all_data = []
    all_labels = []

    for subject in subject_list:

        print(f"\nProcessing Subject: {subject}")

        subject_path = os.path.join(
            DATASET_PATH,
            subject,
            "p", "spoclab", "users",
            "szhao", "EEG", "data",
            subject
        )

        cnt_file = [f for f in os.listdir(subject_path) if f.endswith(".cnt")][0]
        cnt_path = os.path.join(subject_path, cnt_file)

        raw = load_raw_cnt(cnt_path)
        raw = apply_preprocessing(raw)

        data = raw.get_data()
        sfreq = int(raw.info['sfreq'])

        epoch_file = os.path.join(subject_path, "epoch_inds")
        epoch_mat = scipy.io.loadmat(epoch_file)

        clearing_inds = epoch_mat["clearing_inds"][0]
        thinking_inds = epoch_mat["thinking_inds"][0]

        segment_length = 5 * sfreq

        # ============================
        # REST WINDOWS
        # ============================
        print("Processing Rest segments...")

        for start_array in tqdm(clearing_inds):

            # unwrap MATLAB nesting
            while isinstance(start_array, np.ndarray):
                start_array = start_array[0]

            start = int(start_array)
            end = start + segment_length

            segment = data[:, start:end]
            segment = zscore_normalize(segment)

            windows = sliding_window(segment, WINDOW_SIZE, STEP_SIZE)

            for w in windows[:20]:
                all_data.append(w)
                all_labels.append(0)

        # ============================
        # IMAGINED WINDOWS
        # ============================
        print("Processing Imagined segments...")

        for start_array in tqdm(thinking_inds):

            while isinstance(start_array, np.ndarray):
                start_array = start_array[0]

            start = int(start_array)
            end = start + segment_length

            segment = data[:, start:end]
            segment = zscore_normalize(segment)

            windows = sliding_window(segment, WINDOW_SIZE, STEP_SIZE)

            for w in windows[:20]:
                all_data.append(w)
                all_labels.append(1)

    X = np.array(all_data, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)

    print("\nFinal Dataset Shape:", X.shape)
    print("Labels Shape:", y.shape)

    return X, y