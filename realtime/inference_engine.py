from realtime.eeg_loader import load_eeg
from realtime.window_predictor import create_windows
from realtime.voting import majority_vote

from prediction.predict import Predictor


class InferenceEngine:

    def __init__(self):
        self.predictor = Predictor()

    def predict_file(self, cnt_file):

        print("Loading EEG...")

        eeg = load_eeg(cnt_file)

        print("Creating Windows...")

        windows = create_windows(eeg)

        print("Total Windows:", len(windows))

        print("Predicting...")

        predictions = self.predictor.predict_windows(windows)

        print("Prediction type:", type(predictions))
        print("Number of predictions:", len(predictions))

        if len(predictions) > 0:
            print("First 5 predictions:", predictions[:5])

        print("Voting...")

        final_word, confidence = majority_vote(predictions)

        print("Voting completed")

        return final_word, confidence