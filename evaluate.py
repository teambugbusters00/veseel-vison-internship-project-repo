
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from core.load_plugins import load_plugins
from core.pipeline import choose_device
from plugins.metrics.classification import compute_classification_metrics
from plugins.metrics.visualization import plot_confusion_matrix, plot_pr, plot_roc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = choose_device(cfg["training"].get("device", "auto"))
    plugins = load_plugins(cfg)

    model = plugins["model"].model.to(device)
    state = torch.load(args.weights, map_location=device)
    if "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.eval()

    batch_size = int(cfg["training"]["batch_size"])
    loader = DataLoader(
        plugins["datasets"]["test"],
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    probabilities, targets = [], []
    with torch.no_grad():
        for x, y in loader:
            logits = model(x.to(device))
            probabilities.extend(torch.sigmoid(logits).view(-1).cpu().numpy().tolist())
            targets.extend(y.numpy().astype(int).tolist())

    metrics = compute_classification_metrics(targets, probabilities)
    out_dir = Path(args.output_dir or cfg.get("output", {}).get("directory", "outputs")) / "evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame([{
        k: v for k, v in metrics.items()
        if not isinstance(v, (dict, list))
    }]).to_csv(out_dir / "metrics.csv", index=False)

    report = classification_report(targets, (np.asarray(probabilities) >= 0.5).astype(int), digits=4, zero_division=0)
    (out_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    cm = np.asarray(metrics["confusion_matrix"])
    plot_confusion_matrix(cm, ["Negative", "Positive"], out_dir / "confusion_matrix.html")

    if metrics["roc_curve"] is not None:
        plot_roc(
            metrics["roc_curve"]["fpr"],
            metrics["roc_curve"]["tpr"],
            metrics["roc_auc"],
            out_dir / "roc_curve.html",
        )
        plot_pr(
            metrics["pr_curve"]["recall"],
            metrics["pr_curve"]["precision"],
            metrics["pr_auc"],
            out_dir / "precision_recall_curve.html",
        )

    print("TEST SET METRICS")
    print(json.dumps(metrics, indent=2))
    print(f"saved evaluation outputs: {out_dir}")


if __name__ == "__main__":
    main()
