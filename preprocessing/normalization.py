import numpy as np


def zscore_normalize(data):
    """
    Z-score normalization per channel
    data shape: [channels, time]
    """
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    return (data - mean) / (std + 1e-8)