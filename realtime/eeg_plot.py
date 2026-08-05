import matplotlib.pyplot as plt


def plot_eeg(eeg):

    """
    eeg shape:
    (64, samples)
    """

    plt.figure(figsize=(10,4))

    plt.plot(eeg[0])

    plt.title("EEG Signal (Channel FP1)")
    plt.xlabel("Samples")
    plt.ylabel("Amplitude")

    plt.grid(True)

    plt.show()