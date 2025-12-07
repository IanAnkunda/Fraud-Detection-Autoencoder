"""
fraud_detection_autoencoder.py

Fraud Detection using a Deep Learning AutoEncoder (PyOD)
Course: MSCS-633 – Advanced Artificial Intelligence
Author: Ian Asiimwe Ankunda
Date: December 2025

This script:
    • Loads an anonymized credit card fraud dataset from Kaggle.
    • Preprocesses and normalizes the data.
    • Trains a PyOD AutoEncoder model for anomaly detection.
    • Evaluates the model using confusion matrix, classification report, and ROC-AUC.
    • Visualizes reconstruction errors to show separation of normal vs fraud transactions.

Clean-code principles applied:
    – Meaningful variable names
    – Modular functions
    – Comments explaining intent (not obvious code)
    – Avoiding deeply nested structures
    – Single-responsibility per function
    – Readable formatting and docstrings
"""

# -----------------------------
# Imports
# -----------------------------
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

from pyod.models.auto_encoder import AutoEncoder

RANDOM_STATE = 42


# -----------------------------
# Data Loading
# -----------------------------
def load_dataset(csv_path: str) -> pd.DataFrame:
    """
    Load the fraud dataset from a CSV file.
    Raises a helpful error if the path is wrong.
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at: {csv_path}")
    return pd.read_csv(csv_path)


# -----------------------------
# Preprocessing
# -----------------------------
def preprocess(df: pd.DataFrame, label_col: str):
    """
    Split dataset into features + labels.
    Normalize features for neural network stability.
    """
    features = df.drop(columns=[label_col])
    labels = df[label_col].values

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test


# -----------------------------
# Model Training
# -----------------------------
def build_autoencoder(contamination_rate: float) -> AutoEncoder:
    """
    Build and configure a PyOD AutoEncoder model.
    """
    return AutoEncoder(
        hidden_neurons=[64, 32, 16, 32, 64],  # symmetric architecture
        epochs=30,
        batch_size=256,
        contamination=contamination_rate,
        verbose=1,
        random_state=RANDOM_STATE
    )


def train_model(model: AutoEncoder, X_train: np.ndarray):
    """
    Train the AutoEncoder on training data.
    """
    model.fit(X_train)
    return model


# -----------------------------
# Evaluation
# -----------------------------
def evaluate_model(model: AutoEncoder, X_test: np.ndarray, y_test: np.ndarray):
    """
    Evaluate model predictions and print clean, readable metrics.
    """
    predictions = model.predict(X_test)
    scores = model.decision_function(X_test)

    print("\n=== Confusion Matrix ===")
    print(confusion_matrix(y_test, predictions))

    print("\n=== Classification Report ===")
    print(classification_report(y_test, predictions, digits=4))

    try:
        auc = roc_auc_score(y_test, scores)
        print(f"ROC-AUC Score: {auc:.4f}")
    except ValueError:
        print("ROC-AUC could not be calculated due to missing class variance.")


# -----------------------------
# Visualization
# -----------------------------
def plot_reconstruction_scores(model: AutoEncoder, X_test: np.ndarray, y_test: np.ndarray):
    """
    Plot reconstruction error distributions for fraud vs normal samples.
    """
    scores = model.decision_function(X_test)

    normal_scores = scores[y_test == 0]
    fraud_scores = scores[y_test == 1]

    plt.figure(figsize=(9, 5))
    plt.hist(normal_scores, bins=50, alpha=0.6, label="Normal Transactions")
    plt.hist(fraud_scores, bins=50, alpha=0.6, label="Fraudulent Transactions")

    plt.title("Reconstruction Error Distribution")
    plt.xlabel("Anomaly Score")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


# -----------------------------
# Main Execution Flow
# -----------------------------
def main():
    """
    Main entry point for building, training, and evaluating the AutoEncoder model.
    """

    # Update this based on your downloaded Kaggle file
    dataset_path = "creditcard.csv"  # or fraudTest.csv/fraudTrain.csv

    print("Loading dataset...")
    df = load_dataset(dataset_path)

    label_column = "Class"  # update if dataset uses a different label name
    fraud_rate = df[label_column].mean()

    print(f"Detected fraud rate in dataset: {fraud_rate:.4f}")

    print("\nPreprocessing data...")
    X_train, X_test, y_train, y_test = preprocess(df, label_column)

    print("\nBuilding AutoEncoder model...")
    model = build_autoencoder(contamination_rate=fraud_rate)

    print("\nTraining model...")
    train_model(model, X_train)

    print("\nEvaluating model...")
    evaluate_model(model, X_test, y_test)

    print("\nVisualizing reconstruction error patterns...")
    plot_reconstruction_scores(model, X_test, y_test)


# Execute only when run directly (clean coding practice)
if __name__ == "__main__":
    main()
