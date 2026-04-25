import numpy as np


def sliding_window(data, window_size, step_size):
    """
    Create overlapping sliding windows
    data shape: [channels, time]
    """

    n_channels, n_samples = data.shape
    windows = []

    for start in range(0, n_samples - window_size, step_size):
        end = start + window_size
        window = data[:, start:end]
        windows.append(window)

    return np.array(windows)