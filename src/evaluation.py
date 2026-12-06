"""
evaluation.py - metrics for multi-class emotion recognition.

We report MACRO averages: the score is computed for each emotion separately and
then averaged, so small classes (e.g. neutral) count as much as big ones.
"""

from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def compute_metrics(y_true, y_pred) -> Dict[str, float]:
    """Accuracy plus macro-averaged precision, recall and F1."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def make_confusion_matrix(y_true, y_pred, n_classes: int) -> List[List[int]]:
    """Confusion matrix with a fixed size, even if some class is never predicted."""
    return confusion_matrix(y_true, y_pred, labels=list(range(n_classes))).tolist()


def make_report(y_true, y_pred, class_names: List[str]) -> str:
    """Text classification report (precision / recall / F1 per emotion)."""
    return classification_report(
        y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, zero_division=0, digits=3
    )


def per_class_recall(matrix: List[List[int]], class_names: List[str]) -> Dict[str, float]:
    """Share of each emotion that was recognised correctly (diagonal / row sum)."""
    matrix = np.array(matrix, dtype=float)
    totals = matrix.sum(axis=1)
    return {name: float(matrix[i, i] / totals[i]) if totals[i] else 0.0 for i, name in enumerate(class_names)}
