
from pathlib import Path
import json

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(path), include_plotlyjs="cdn")
    return path


def plot_training_history(history, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(history)

    if df.empty:
        return []

    saved = []

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["train_loss"], mode="lines+markers", name="Train Loss"))
    fig.add_trace(go.Scatter(x=df["epoch"], y=df["val_loss"], mode="lines+markers", name="Validation Loss"))
    fig.update_layout(title="Training and Validation Loss", xaxis_title="Epoch", yaxis_title="Loss")
    saved.append(_save(fig, output_dir / "loss_curve.html"))

    for metric in ["roc_auc", "pr_auc", "precision", "recall", "f1"]:
        if metric not in df.columns:
            continue
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["epoch"], y=df[metric], mode="lines+markers", name=metric.upper()))
        fig.update_layout(
            title=f"{metric.upper()} by Epoch",
            xaxis_title="Epoch",
            yaxis_title=metric.upper(),
            yaxis=dict(range=[0, 1]),
        )
        saved.append(_save(fig, output_dir / f"{metric}_curve.html"))

    if "learning_rate" in df.columns:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=df["epoch"], y=df["learning_rate"], mode="lines+markers", name="Learning Rate"))
        fig.update_layout(title="Learning Rate by Epoch", xaxis_title="Epoch", yaxis_title="Learning Rate")
        saved.append(_save(fig, output_dir / "learning_rate_curve.html"))

    return saved


def plot_confusion_matrix(cm, labels, output_path):
    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=cm,
            texttemplate="%{text}",
            hovertemplate="Actual=%{y}<br>Predicted=%{x}<br>Count=%{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="Actual",
    )
    return _save(fig, output_path)


def plot_roc(fpr, tpr, auc_value, output_path):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"ROC-AUC={auc_value:.4f}"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance"))
    fig.update_layout(
        title="Receiver Operating Characteristic",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
    )
    return _save(fig, output_path)


def plot_pr(recall, precision, ap, output_path):
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=f"PR-AUC={ap:.4f}"))
    fig.update_layout(
        title="Precision-Recall Curve",
        xaxis_title="Recall",
        yaxis_title="Precision",
    )
    return _save(fig, output_path)
