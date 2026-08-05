import os
import numpy as np
import scipy.io
from tqdm import tqdm

from preprocessing.filtering import load_raw_cnt, apply_preprocessing
from preprocessing.windowing import sliding_window
from preprocessing.normalization import zscore_normalize

# Correct dataset location
DATASET_PATH = r"C:\Users\Asus\Desktop\codex\datasets"

WINDOW_SIZE = 500
STEP_SIZE = 50

WORD_LIST = ['iy', 'uw', 'piy', 'tiy', 'pat', 'pot']

def add_gaussian_noise(signal):
    noise = np.random.normal(
        0,
        0.01,
        signal.shape
    )

    return signal + noise

def build_word_dataset(subject_list):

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

        # Debug information
        print("Subject Path:", subject_path)
        print("Subject Exists:", os.path.exists(subject_path))

        epoch_file = os.path.join(subject_path, "epoch_inds.mat")
        print("Epoch Exists:", os.path.exists(epoch_file))

        id_p_file = os.path.join(
            subject_path,
            "kinect_data",
            "ID_p.txt"
        )
        print("ID_p Exists:", os.path.exists(id_p_file))

        # -----------------------------
        # Find CNT file safely
        # -----------------------------
        cnt_files = [
            f for f in os.listdir(subject_path)
            if f.endswith(".cnt")
        ]

        if len(cnt_files) == 0:
            print(f"No CNT file found for {subject}")
            continue

        cnt_path = os.path.join(subject_path, cnt_files[0])

        # -----------------------------
        # Load and preprocess EEG
        # -----------------------------
        raw = load_raw_cnt(cnt_path)
        # Remove non-EEG channels
        bad_channels = ["VEO", "HEO", "EKG", "EMG"]

        existing = [ch for ch in bad_channels if ch in raw.ch_names]

        raw.drop_channels(existing)

        print("\nChannels after removal:")
        print(len(raw.ch_names))
        print(raw.ch_names)
        raw = apply_preprocessing(raw)

        print("\n====================")
        print("CHANNEL NAMES")
        print("====================")
        print(raw.ch_names)

        print("\nTOTAL CHANNELS:")
        print(len(raw.ch_names))

        data = raw.get_data()
        sfreq = int(raw.info['sfreq'])

        # -----------------------------
        # Load epoch indices
        # -----------------------------
        epoch_mat = scipy.io.loadmat(epoch_file)

        thinking_inds = epoch_mat["thinking_inds"][0]

        segment_length = 5 * sfreq

        print("Processing Imagined Word segments...")

        for trial_index, start_array in enumerate(tqdm(thinking_inds)):

            while isinstance(start_array, np.ndarray):
                start_array = start_array[0]

            start = int(start_array)
            end = start + segment_length

            segment = data[:, start:end]

            # normalize
            segment = zscore_normalize(segment)

            # sliding window
            windows = sliding_window(
                segment,
                WINDOW_SIZE,
                STEP_SIZE
            )

            # word labeling
            word_position = trial_index % 11

            if word_position < 6:
                label = word_position

                for w in windows[:20]:

                    # Original sample
                    all_data.append(w)
                    all_labels.append(label)

                    # Augmented sample
                    augmented = add_gaussian_noise(w)

                    all_data.append(augmented)
                    all_labels.append(label)

    X = np.array(all_data, dtype=np.float32)
    y = np.array(all_labels, dtype=np.int64)

    print("\nFinal Word Dataset Shape:", X.shape)
    print("Labels Shape:", y.shape)
    print("Classes:", WORD_LIST)

    return X, y