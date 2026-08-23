import numpy as np

from realtime.eeg_loader import load_eeg
from realtime.window_predictor import create_windows
from realtime.voting import majority_vote

from prediction.predict import Predictor


class InferenceEngine:

    def __init__(self):

        print("Initializing Inference Engine...")

        self.predictor = Predictor()

        print("Inference Engine Ready!")

    # =====================================================
    # Helper: build the extra GUI-facing fields from data
    # that is already available in local scope. This does
    # NOT touch majority_vote(), the model, or the decision
    # logic in any way - it only exposes shapes/counts that
    # already exist as local variables.
    # =====================================================
    @staticmethod
    def _extra_result_fields(eeg, windows, predictions):

        try:
            input_shape = tuple(np.shape(eeg))
        except Exception:
            input_shape = None

        try:
            windows_arr = np.asarray(windows)
            window_shape = tuple(windows_arr.shape)
            window_size = windows_arr.shape[-1] if windows_arr.ndim >= 1 else None
        except Exception:
            window_shape = None
            window_size = None

        return {
            "input_shape": input_shape,
            "window_shape": window_shape,
            "window_size": window_size,
            "total_windows": len(windows),
            "num_predictions": len(predictions),
        }

    # =====================================================
    # PREDICT EEG DATA
    # =====================================================

    def predict_eeg(self, eeg):

        print("\n========== REALTIME PREDICTION ==========")

        # -----------------------------------------
        # Create EEG windows
        # -----------------------------------------

        print("Creating Windows...")

        windows = create_windows(eeg)

        print("Total Windows:", len(windows))

        if len(windows) == 0:

            raise ValueError(
                "No EEG windows were created."
            )

        # -----------------------------------------
        # CNN-BiLSTM Prediction
        # -----------------------------------------

        print("Predicting...")

        predictions = self.predictor.predict_windows(
            windows
        )

        print(
            "Number of predictions:",
            len(predictions)
        )

        # -----------------------------------------
        # Majority Voting
        # -----------------------------------------

        print("Applying Majority Voting...")

        result = majority_vote(predictions)

        # -----------------------------------------
        # Extract Results
        # -----------------------------------------

        final_word = result["final_word"]

        top_candidate = result["top_candidate"]

        vote_confidence = result["vote_confidence"]

        model_confidence = result["model_confidence"]

        threshold = result["threshold"]

        status = result["status"]

        # -----------------------------------------
        # Print Results
        # -----------------------------------------

        print("\n========== PREDICTION RESULT ==========")

        print("Predicted Word:", final_word)

        print("Top Candidate:", top_candidate)

        print(
            f"Vote Confidence: "
            f"{vote_confidence * 100:.2f}%"
        )

        print(
            f"Average Model Confidence: "
            f"{model_confidence * 100:.2f}%"
        )

        print(
            f"Confidence Threshold: "
            f"{threshold * 100:.2f}%"
        )

        print("Status:", status)

        print("========================================")

        # -----------------------------------------
        # Expose additional fields for the GUI (input/window
        # shapes, counts). These are read-only additions built
        # from local variables above; nothing about how
        # final_word/top_candidate/vote_confidence/model_confidence/
        # threshold/status are computed has changed.
        # -----------------------------------------

        result.update(self._extra_result_fields(eeg, windows, predictions))

        # -----------------------------------------
        # Return complete result
        # -----------------------------------------

        return result

    # =====================================================
    # PREDICT CNT FILE
    # =====================================================

    def predict_file(self, cnt_file):

        print("\n========== REALTIME PREDICTION ==========")

        # -----------------------------------------
        # Load EEG
        # -----------------------------------------

        print("Loading EEG...")

        eeg = load_eeg(cnt_file)

        print("EEG Loaded Successfully!")

        # -----------------------------------------
        # Create Windows
        # -----------------------------------------

        print("Creating Windows...")

        windows = create_windows(eeg)

        print("Total Windows:", len(windows))

        if len(windows) == 0:

            raise ValueError(
                "No EEG windows were created."
            )

        # -----------------------------------------
        # Prediction
        # -----------------------------------------

        print("Predicting...")

        predictions = self.predictor.predict_windows(
            windows
        )

        print(
            "Number of predictions:",
            len(predictions)
        )

        if len(predictions) > 0:

            print(
                "First 5 predictions:",
                predictions[:5]
            )

        # -----------------------------------------
        # Majority Voting
        # -----------------------------------------

        print("Applying Majority Voting...")

        result = majority_vote(predictions)

        # -----------------------------------------
        # Extract Results
        # -----------------------------------------

        final_word = result["final_word"]

        top_candidate = result["top_candidate"]

        vote_confidence = result["vote_confidence"]

        model_confidence = result["model_confidence"]

        threshold = result["threshold"]

        status = result["status"]

        # -----------------------------------------
        # Print Results
        # -----------------------------------------

        print("\n========== PREDICTION RESULT ==========")

        print("Predicted Word:", final_word)

        print("Top Candidate:", top_candidate)

        print(
            f"Vote Confidence: "
            f"{vote_confidence * 100:.2f}%"
        )

        print(
            f"Average Model Confidence: "
            f"{model_confidence * 100:.2f}%"
        )

        print(
            f"Confidence Threshold: "
            f"{threshold * 100:.2f}%"
        )

        print("Status:", status)

        print("========================================")

        # -----------------------------------------
        # Same additional fields as predict_eeg(), for consistency.
        # -----------------------------------------

        result.update(self._extra_result_fields(eeg, windows, predictions))

        # -----------------------------------------
        # Return complete result
        # -----------------------------------------

        return result