import numpy as np

WINDOW_SIZE = 500
STEP_SIZE = 250      # Increased from 50
MAX_WINDOWS = 100    # Predict only first 100 windows


def create_windows(eeg):

    windows = []

    total_samples = eeg.shape[1]

    for start in range(0, total_samples - WINDOW_SIZE + 1, STEP_SIZE):

        end = start + WINDOW_SIZE

        windows.append(eeg[:, start:end])

        # Stop after creating 100 windows
        if len(windows) >= MAX_WINDOWS:
            break

    return np.array(windows, dtype=np.float32)