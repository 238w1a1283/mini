import numpy as np


def add_gaussian_noise(signal, noise_std=0.01):
    noise = np.random.normal(0, noise_std, signal.shape)
    return signal + noise


def amplitude_scaling(signal, scale_range=(0.9, 1.1)):
    scale = np.random.uniform(scale_range[0], scale_range[1])
    return signal * scale


def time_shift(signal, shift_max=20):
    shift = np.random.randint(-shift_max, shift_max)
    return np.roll(signal, shift, axis=1)


def augment_sample(signal):
    augmented = signal.copy()

    if np.random.rand() < 0.5:
        augmented = add_gaussian_noise(augmented)

    if np.random.rand() < 0.5:
        augmented = amplitude_scaling(augmented)

    if np.random.rand() < 0.5:
        augmented = time_shift(augmented)

    return augmented