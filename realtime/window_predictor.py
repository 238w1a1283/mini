import numpy as np


# ==================================================
# EEG WINDOW CONFIGURATION
# ==================================================

WINDOW_SIZE = 500

# 50% overlap
STEP_SIZE = 250

# Maximum number of windows
MAX_WINDOWS = 100


# ==================================================
# CREATE EEG WINDOWS
# ==================================================

def create_windows(eeg):

    print("\n========== WINDOW CREATION ==========")

    # ----------------------------------------------
    # Check input shape
    # ----------------------------------------------

    print("Input EEG Shape:", eeg.shape)

    if eeg.ndim != 2:

        raise ValueError(
            f"Expected EEG shape (channels, samples), "
            f"but received {eeg.shape}"
        )

    channels = eeg.shape[0]
    total_samples = eeg.shape[1]

    print("Channels:", channels)
    print("Total Samples:", total_samples)

    # ----------------------------------------------
    # Check channel count
    # ----------------------------------------------

    if channels != 64:

        raise ValueError(
            f"Expected 64 EEG channels, "
            f"but received {channels}"
        )

    # ----------------------------------------------
    # Create windows
    # ----------------------------------------------

    windows = []

    for start in range(
        0,
        total_samples - WINDOW_SIZE + 1,
        STEP_SIZE
    ):

        end = start + WINDOW_SIZE

        window = eeg[:, start:end]

        windows.append(window)

        # Stop after MAX_WINDOWS
        if len(windows) >= MAX_WINDOWS:
            break

    # ----------------------------------------------
    # Convert to NumPy array
    # ----------------------------------------------

    windows = np.array(
        windows,
        dtype=np.float32
    )

    print("Window Shape:", windows.shape)
    print("Total Windows:", len(windows))

    # ----------------------------------------------
    # Make sure windows were created
    # ----------------------------------------------

    if len(windows) == 0:

        raise ValueError(
            "No valid EEG windows were created."
        )

    # ----------------------------------------------
    # Verify channels
    # ----------------------------------------------

    if windows.shape[1] != 64:

        raise ValueError(
            f"Incorrect channel dimension: "
            f"{windows.shape}"
        )

    # ----------------------------------------------
    # Verify samples
    # ----------------------------------------------

    if windows.shape[2] != 500:

        raise ValueError(
            f"Incorrect window size: "
            f"{windows.shape}"
        )

    print("Window Format: (windows, 64, 500)")
    print("Window Creation Successful!")

    return windows