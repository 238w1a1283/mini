from preprocessing.word_dataset_builder import build_word_dataset

from evaluation.monte_carlo import monte_carlo_evaluation

from evaluation.las_vegas import las_vegas_search


# ========================================
# Subjects
# ========================================

subjects = [
    "MM05",
    "MM08",
    "MM09",
    "MM10"
]


# ========================================
# Build EEG Word Dataset
# ========================================

print("\nBuilding Word Dataset...")

X, y = build_word_dataset(subjects)

print("\nWord Dataset Ready!")

print("Dataset Shape:", X.shape)
print("Labels Shape:", y.shape)


# ========================================
# Monte Carlo Evaluation
# ========================================

print("\nStarting Monte Carlo Evaluation...")

monte_carlo_results = monte_carlo_evaluation(
    X,
    y,
    runs=2
)


# ========================================
# Las Vegas Randomized Search
# ========================================

print("\nStarting Las Vegas Search...")

model, test_accuracy, test_f1, validation_accuracy = (
    las_vegas_search(
        X,
        y,
        target_accuracy=0.80,
        max_attempts=2
    )
)


# ========================================
# Final Las Vegas Results
# ========================================

print("\n")
print("=" * 50)
print("       FINAL LAS VEGAS RESULTS")
print("=" * 50)

print(
    f"Validation Accuracy : "
    f"{validation_accuracy:.2f}%"
)

print(
    f"Test Accuracy       : "
    f"{test_accuracy * 100:.2f}%"
)

print(
    f"Test F1 Score       : "
    f"{test_f1:.4f}"
)

print("=" * 50)