import torch
import numpy as np

from models.brain_switch_model import EEGWordClassifier

# Word labels
CLASSES = [
    "iy",
    "uw",
    "piy",
    "tiy",
    "pat",
    "pot"
]


class Predictor:

    def __init__(self):

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = EEGWordClassifier(
            n_channels=64,
            n_classes=6
        ).to(self.device)

        self.model.load_state_dict(
            torch.load(
                "saved_models/cnn_bilstm_augmented.pth",
                map_location=self.device
            )
        )

        self.model.eval()

        print("Model Loaded Successfully!")

    def predict(self, eeg_window):
        """
        Predict a single EEG window.
        """

        eeg_window = np.asarray(
            eeg_window,
            dtype=np.float32
        )

        eeg_window = np.expand_dims(
            eeg_window,
            axis=0
        )

        eeg_window = torch.from_numpy(
            eeg_window
        ).to(self.device)

        with torch.no_grad():

            output = self.model(eeg_window)

            probabilities = torch.softmax(
                output,
                dim=1
            )

            prediction = torch.argmax(
                probabilities,
                dim=1
            ).item()

            confidence = probabilities[
                0,
                prediction
            ].item()

        return CLASSES[prediction], confidence

    def predict_windows(self, windows):
        """
        Predict all EEG windows together.

        Returns:
            List of (word, confidence) tuples
        """

        windows = np.asarray(
            windows,
            dtype=np.float32
        )

        windows = torch.from_numpy(
            windows
        ).to(self.device)

        with torch.no_grad():

            outputs = self.model(windows)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )

            predictions = torch.argmax(
                probabilities,
                dim=1
            )

        results = []

        for pred, prob in zip(
            predictions,
            probabilities
        ):

            word = CLASSES[pred.item()]

            confidence = prob[pred].item()

            results.append(
                (word, confidence)
            )

        return results