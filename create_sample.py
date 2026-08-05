import numpy as np

sample = np.random.randn(64, 500).astype(np.float32)

np.save("sample_eeg.npy", sample)

print("sample_eeg.npy created")