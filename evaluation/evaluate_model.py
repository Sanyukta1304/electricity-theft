import sys, os
sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)
from models.random_forest_model import load_data, train_model

def evaluate(path):
    # -------------------------------
    # Load data
    # -------------------------------
    X, y, features = load_data(path)

    # -------------------------------
    # Train a fresh model
    # -------------------------------
    print("=== Training model for evaluation ===")
    rf, X_test, y_test = train_model(X, y)

    # -------------------------------
    # Predictions
    # -------------------------------
    y_pred = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]  # probability for "Unfaithful"

    # -------------------------------
    # Classification metrics
    # -------------------------------
    classes = rf.classes_
    recall_vals = [recall_score(y_test, y_pred, pos_label=c) * 100 for c in classes]
    precision_vals = [precision_score(y_test, y_pred, pos_label=c) * 100 for c in classes]
    f1_vals = [f1_score(y_test, y_pred, pos_label=c) * 100 for c in classes]
    accuracy_val = accuracy_score(y_test, y_pred) * 100
    auc_val = roc_auc_score((y_test == "Unfaithful").astype(int), y_proba) * 100

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred))

    # -------------------------------
    # Feature importance
    # -------------------------------
    importances = rf.feature_importances_
    print("\n=== Feature Importance ===")
    for feat, imp in zip(features, importances):
        print(f"{feat}: {imp:.4f}")

    # -------------------------------
    # Confusion matrix
    # -------------------------------
    cm = confusion_matrix(y_test, y_pred, labels=classes)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=classes)
    disp.plot(cmap="Blues")
    plt.title("Confusion Matrix")
    plt.show()

    # -------------------------------
    # ROC curve
    # -------------------------------
    fpr, tpr, _ = roc_curve(y_test, y_proba, pos_label="Unfaithful")
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {auc_val:.2f}%)")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.show()

    # -------------------------------
    # Bar plots for metrics
    # -------------------------------
    x = np.arange(len(classes))
    width = 0.2

    fig, ax = plt.subplots(figsize=(10,5))
    ax.bar(x - width, recall_vals, width, label='Recall')
    ax.bar(x, precision_vals, width, label='Precision')
    ax.bar(x + width, f1_vals, width, label='F1-Score')
    ax.set_xticks(x)
    ax.set_xticklabels(classes)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Classification Metrics per Class")
    ax.legend()
    plt.show()

    # Accuracy & ROC-AUC bar
    plt.figure(figsize=(6,4))
    plt.bar(['Accuracy', 'ROC-AUC'], [accuracy_val, auc_val], color=['skyblue', 'orange'])
    plt.ylim(0, 100)
    plt.title("Overall Accuracy and ROC-AUC")
    plt.ylabel("Percentage (%)")
    plt.show()

    # -------------------------------
    # Feature importance plot
    # -------------------------------
    plt.figure(figsize=(8,5))
    plt.bar(features, importances, color='green')
    plt.xticks(rotation=45)
    plt.ylabel("Importance")
    plt.title("Feature Importance")
    plt.show()

if __name__ == "__main__":
    evaluate("data/electricity_theft_optimized.csv")
