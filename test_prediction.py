import numpy as np

from prediction.predict import Predictor

predictor = Predictor()

sample = np.random.randn(64, 500)

word, confidence = predictor.predict(sample)

print("Prediction :", word)
print("Confidence :", confidence)