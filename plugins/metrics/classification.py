
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)


def compute_classification_metrics(targets, probabilities, threshold=0.5):
    targets = np.asarray(targets).astype(int)
    probabilities = np.asarray(probabilities).astype(float)
    predictions = (probabilities >= threshold).astype(int)

    result = {
        "threshold": float(threshold),
        "precision": float(precision_score(targets, predictions, zero_division=0)),
        "recall": float(recall_score(targets, predictions, zero_division=0)),
        "f1": float(f1_score(targets, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(targets, predictions).tolist(),
    }

    if len(np.unique(targets)) == 2:
        result["roc_auc"] = float(roc_auc_score(targets, probabilities))
        result["pr_auc"] = float(average_precision_score(targets, probabilities))
        fpr, tpr, _ = roc_curve(targets, probabilities)
        pr_precision, pr_recall, _ = precision_recall_curve(targets, probabilities)
        result["roc_curve"] = {
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
        }
        result["pr_curve"] = {
            "precision": pr_precision.tolist(),
            "recall": pr_recall.tolist(),
        }
    else:
        result["roc_auc"] = None
        result["pr_auc"] = None
        result["roc_curve"] = None
        result["pr_curve"] = None

    return result
