from preprocessing.word_dataset_builder import build_word_dataset
from training.train_word_model import train_model
from training.train_brain_switch import train_model
subjects = [
    "MM05",
    "MM08",
    "MM09",
    "MM10"
]

X, y = build_word_dataset(subjects)

print("Word Dataset Ready!")

model = train_model(X, y)