import os

import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from models.brain_switch_model import EEGWordClassifier


def train_model(X, y, seed=42):

    # =========================================================
    # DEVICE
    # =========================================================

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("\nDevice:", device)

    # Create folder for saved models
    os.makedirs("saved_models", exist_ok=True)


    # =========================================================
    # DATASET SPLIT
    # 70% TRAIN
    # 10% VALIDATION
    # 20% TEST
    # =========================================================

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.125,
        random_state=seed,
        stratify=y_train_val
    )


    print("\n========== DATA SPLIT ==========")

    print("Training Samples   :", len(X_train))
    print("Validation Samples :", len(X_val))
    print("Testing Samples    :", len(X_test))


    # =========================================================
    # CONVERT TO PYTORCH TENSORS
    # =========================================================

    X_train = torch.tensor(
        X_train,
        dtype=torch.float32
    )

    y_train = torch.tensor(
        y_train,
        dtype=torch.long
    )

    X_val = torch.tensor(
        X_val,
        dtype=torch.float32
    )

    y_val = torch.tensor(
        y_val,
        dtype=torch.long
    )

    X_test = torch.tensor(
        X_test,
        dtype=torch.float32
    )

    y_test = torch.tensor(
        y_test,
        dtype=torch.long
    )


    # =========================================================
    # DATALOADERS
    # =========================================================

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )

    val_loader = DataLoader(
        TensorDataset(X_val, y_val),
        batch_size=64,
        shuffle=False
    )


    # =========================================================
    # CNN-BILSTM MODEL
    # =========================================================

    model = EEGWordClassifier(
        n_channels=X.shape[1],
        n_classes=6
    ).to(device)


    # =========================================================
    # LOSS FUNCTION
    # =========================================================

    criterion = nn.CrossEntropyLoss()


    # =========================================================
    # OPTIMIZER
    # =========================================================

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0005
    )


    # =========================================================
    # TRAINING SETTINGS
    # =========================================================

    epochs = 25

    # IMPORTANT:
    # Used for Best Model Checkpointing

    best_val_accuracy = 0.0


    # =========================================================
    # TRAINING LOOP
    # =========================================================

    for epoch in range(epochs):

        # -----------------------------------------------------
        # TRAINING MODE
        # -----------------------------------------------------

        model.train()

        total_loss = 0.0


        # -----------------------------------------------------
        # TRAINING BATCHES
        # -----------------------------------------------------

        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)


            # Clear previous gradients
            optimizer.zero_grad()


            # Forward pass
            outputs = model(inputs)


            # Calculate loss
            loss = criterion(
                outputs,
                labels
            )


            # Backpropagation
            loss.backward()


            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )


            # Update model weights
            optimizer.step()


            # Add batch loss
            total_loss += loss.item()


        # -----------------------------------------------------
        # TRAINING LOSS
        # -----------------------------------------------------

        print(
            f"\nEpoch {epoch + 1}/{epochs}"
        )

        print(
            f"Training Loss: {total_loss:.4f}"
        )


        # =====================================================
        # VALIDATION
        # =====================================================

        model.eval()

        correct = 0
        total = 0


        with torch.no_grad():

            for inputs, labels in val_loader:

                inputs = inputs.to(device)
                labels = labels.to(device)


                # Forward pass
                outputs = model(inputs)


                # Get predicted class
                _, predicted = torch.max(
                    outputs,
                    dim=1
                )


                total += labels.size(0)

                correct += (
                    predicted == labels
                ).sum().item()


        # Calculate validation accuracy
        validation_accuracy = (
            correct / total
        ) * 100


        print(
            f"Validation Accuracy: "
            f"{validation_accuracy:.2f}%"
        )


        # =====================================================
        # BEST MODEL CHECKPOINTING
        # =====================================================

        if validation_accuracy > best_val_accuracy:

            best_val_accuracy = validation_accuracy


            torch.save(
                model.state_dict(),
                "saved_models/cnn_bilstm_augmented.pth"
            )


            print(
                "New Best Model Saved!"
            )


        print(
            f"Best Validation Accuracy: "
            f"{best_val_accuracy:.2f}%"
        )


    # =========================================================
    # LOAD BEST MODEL
    # =========================================================

    print("\n========== LOADING BEST MODEL ==========")


    model.load_state_dict(
        torch.load(
            "saved_models/cnn_bilstm_augmented.pth",
            map_location=device
        )
    )


    # =========================================================
    # FINAL TEST EVALUATION
    # =========================================================

    model.eval()


    with torch.no_grad():

        X_test = X_test.to(device)

        outputs = model(X_test)

        preds = torch.argmax(
            outputs,
            dim=1
        ).cpu().numpy()


    # Convert test labels to NumPy
    y_true = y_test.cpu().numpy()


    # =========================================================
    # TEST ACCURACY
    # =========================================================

    acc = accuracy_score(
        y_true,
        preds
    )


    # =========================================================
    # F1 SCORE
    # =========================================================

    f1 = f1_score(
        y_true,
        preds,
        average="weighted"
    )


    print(
        "\n========== FINAL TEST RESULTS =========="
    )

    print(
        f"Best Validation Accuracy: "
        f"{best_val_accuracy:.2f}%"
    )

    print(
        f"Test Accuracy: "
        f"{acc * 100:.2f}%"
    )

    print(
        f"Test F1 Score: "
        f"{f1:.4f}"
    )


    # =========================================================
    # CLASSIFICATION REPORT
    # =========================================================

    print("\nClassification Report:")

    print(
        classification_report(
            y_true,
            preds
        )
    )


    # =========================================================
    # CONFUSION MATRIX
    # =========================================================

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_true,
            preds
        )
    )


    # =========================================================
    # RETURN
    # =========================================================

    return model, acc, f1, best_val_accuracy