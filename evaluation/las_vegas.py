import random
import numpy as np


def las_vegas_search(
    X,
    y,
    target_accuracy=0.80,
    max_attempts=5
):
    """
    Las Vegas randomized search for a good CNN-BiLSTM model.

    The algorithm randomly selects a training seed,
    trains the model, and accepts the model only when
    the validation accuracy reaches the target.

    Parameters
    ----------
    X : EEG dataset
    y : labels
    target_accuracy : minimum validation accuracy required
    max_attempts : maximum number of randomized attempts

    Returns
    -------
    best_model
    best_test_accuracy
    best_f1
    best_validation_accuracy
    """

    # Import here to avoid circular imports
    from training.train_brain_switch import train_model

    print("\n")
    print("=" * 50)
    print("       LAS VEGAS RANDOMIZED SEARCH")
    print("=" * 50)

    print(f"Target Validation Accuracy : {target_accuracy * 100:.2f}%")
    print(f"Maximum Attempts            : {max_attempts}")

    best_model = None
    best_test_accuracy = 0.0
    best_f1 = 0.0
    best_validation_accuracy = 0.0

    # ------------------------------------------------
    # Randomized search
    # ------------------------------------------------

    for attempt in range(1, max_attempts + 1):

        # Generate a random seed
        seed = random.randint(1, 10000)

        print("\n" + "-" * 50)
        print(f"Las Vegas Attempt {attempt}/{max_attempts}")
        print(f"Random Seed: {seed}")
        print("-" * 50)

        # Train CNN-BiLSTM using the random seed
        model, accuracy, f1, validation_accuracy = train_model(
            X,
            y,
            seed=seed
        )

        print("\nAttempt Results:")
        print(
            f"Validation Accuracy : "
            f"{validation_accuracy:.2f}%"
        )

        print(
            f"Test Accuracy       : "
            f"{accuracy * 100:.2f}%"
        )

        print(
            f"F1 Score            : "
            f"{f1:.4f}"
        )

        # ------------------------------------------------
        # Keep the best model found so far
        # ------------------------------------------------

        if validation_accuracy > best_validation_accuracy:

            best_validation_accuracy = validation_accuracy
            best_test_accuracy = accuracy
            best_f1 = f1
            best_model = model

            print("\nNew Best Model Found!")

        # ------------------------------------------------
        # Las Vegas acceptance condition
        # ------------------------------------------------

        if validation_accuracy >= target_accuracy * 100:

            print("\n" + "=" * 50)
            print("LAS VEGAS SUCCESS")
            print("=" * 50)

            print(
                f"Required Validation Accuracy : "
                f"{target_accuracy * 100:.2f}%"
            )

            print(
                f"Achieved Validation Accuracy : "
                f"{validation_accuracy:.2f}%"
            )

            print(f"Accepted Seed : {seed}")

            print("\nModel accepted.")

            return (
                model,
                accuracy,
                f1,
                validation_accuracy
            )

        else:

            print(
                "\nTarget not reached."
            )

            print(
                "Randomized search will continue..."
            )

    # ------------------------------------------------
    # Maximum attempts reached
    # ------------------------------------------------

    print("\n" + "=" * 50)
    print("LAS VEGAS SEARCH FINISHED")
    print("=" * 50)

    print(
        "Target accuracy was not reached "
        "within the maximum attempts."
    )

    print(
        f"Best Validation Accuracy Found : "
        f"{best_validation_accuracy:.2f}%"
    )

    print(
        f"Best Test Accuracy : "
        f"{best_test_accuracy * 100:.2f}%"
    )

    print(
        f"Best F1 Score : "
        f"{best_f1:.4f}"
    )

    return (
        best_model,
        best_test_accuracy,
        best_f1,
        best_validation_accuracy
    )