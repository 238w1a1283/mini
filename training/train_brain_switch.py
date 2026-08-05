from pyexpat import model

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import confusion_matrix, classification_report

from models.brain_switch_model import EEGWordClassifier


def train_model(X, y):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # -------------------------
    # Train-test split
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.long)

    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.long)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=64,
        shuffle=True
    )

    # -------------------------
    # Model
    # -------------------------
    model = EEGWordClassifier(
        n_channels=X.shape[1],
        n_classes=6
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    # ✅ Lower learning rate
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0005)

    # ✅ More epochs
    epochs = 25

    # -------------------------
    # Training Loop
    # -------------------------
    for epoch in range(epochs):

        model.train()
        total_loss = 0

        for inputs, labels in train_loader:

            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            loss.backward()

            # ✅ Gradient clipping (VERY IMPORTANT for LSTM)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {total_loss:.4f}")

    # -------------------------
    # Evaluation
    # -------------------------
    model.eval()

    with torch.no_grad():
        X_test = X_test.to(device)
        outputs = model(X_test)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

    y_true = y_test.cpu().numpy()

    acc = accuracy_score(y_true, preds)
    f1 = f1_score(y_true, preds, average='weighted')

    print("\nTest Accuracy:", acc)
    print("Test F1 Score:", f1)
    
    import os

    print("\n========== SAVE MODEL ==========")

    save_folder = "saved_models"
    os.makedirs(save_folder, exist_ok=True)

    save_path = os.path.join(save_folder, "cnn_bilstm_augmented.pth")

    torch.save(model.state_dict(), save_path)

    print("Model Saved Successfully!")
    print("Saved at:", save_path)
    print("\nClassification Report:")
    print(classification_report(y_true, preds))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true, preds))

    return model