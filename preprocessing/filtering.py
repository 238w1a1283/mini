import mne

def load_raw_cnt(file_path):
    """
    Load Kara One .cnt EEG file
    """
    raw = mne.io.read_raw_cnt(file_path, preload=True, verbose=False)
    return raw


def apply_preprocessing(raw):
    """
    Apply:
    - Notch filter (50 Hz)
    - Bandpass filter (8–30 Hz)
    - Common Average Reference
    """

    # Remove non-EEG channels
    raw.pick_types(eeg=True, eog=False, ecg=False, emg=False)

    # Notch filter for powerline noise (India: 50 Hz)
    raw.notch_filter(freqs=50)

    # Bandpass filter (Alpha + Beta)
    raw.filter(l_freq=8., h_freq=30.)

    # Common Average Reference
    raw.set_eeg_reference('average', projection=False)

    return raw