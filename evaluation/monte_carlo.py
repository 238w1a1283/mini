import random
import numpy as np
import torch


def set_random_seed(seed):

    # Python random
    random.seed(seed)

    # NumPy random
    np.random.seed(seed)

    # PyTorch random
    torch.manual_seed(seed)

    # CUDA random
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def monte_carlo_evaluation(X, y, runs=5):

    print("\n")
    print("========================================")
    print("       MONTE CARLO EVALUATION")
    print("========================================")

    accuracies = []
    f1_scores = []

    # Import training function
    from training.train_brain_switch import train_model

    for run in range(runs):

        # Different seed for every run
        seed = 42 + run

        print("\n")
        print("----------------------------------------")
        print(f"Monte Carlo Run {run + 1}/{runs}")
        print(f"Random Seed: {seed}")
        print("----------------------------------------")

        # Set random seed
        set_random_seed(seed)

        # Train model using this random seed
        model, accuracy, f1, validation_accuracy = train_model(
            X,
            y,
            seed=seed
        )

        # Store results
        accuracies.append(accuracy)
        f1_scores.append(f1)

        print("\nRun Results:")
        print(f"Validation Accuracy : {validation_accuracy:.2f}%")
        print(f"Test Accuracy : {accuracy * 100:.2f}%")
        print(f"F1 Score : {f1:.4f}")

    # ----------------------------------------
    # Calculate Monte Carlo statistics
    # ----------------------------------------

    mean_accuracy = np.mean(accuracies)
    std_accuracy = np.std(accuracies)

    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)

    print("\n")
    print("========================================")
    print("       MONTE CARLO FINAL RESULTS")
    print("========================================")

    print("\nIndividual Run Accuracies:")

    for i, accuracy in enumerate(accuracies):

        print(
            f"Run {i + 1}: "
            f"{accuracy * 100:.2f}%"
        )

    print("\nIndividual Run F1 Scores:")

    for i, f1 in enumerate(f1_scores):

        print(
            f"Run {i + 1}: "
            f"{f1:.4f}"
        )

    print("\n----------------------------------------")

    print(
        f"Mean Accuracy : "
        f"{mean_accuracy * 100:.2f}%"
    )

    print(
        f"Accuracy Std  : "
        f"{std_accuracy * 100:.2f}%"
    )

    print(
        f"Mean F1 Score : "
        f"{mean_f1:.4f}"
    )

    print(
        f"F1 Std        : "
        f"{std_f1:.4f}"
    )

    print("----------------------------------------")

    return {
        "accuracies": accuracies,
        "f1_scores": f1_scores,
        "mean_accuracy": mean_accuracy,
        "std_accuracy": std_accuracy,
        "mean_f1": mean_f1,
        "std_f1": std_f1
    }