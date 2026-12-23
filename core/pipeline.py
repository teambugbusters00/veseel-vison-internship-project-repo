
import json
import os
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from plugins.metrics.classification import compute_classification_metrics
from plugins.metrics.visualization import (
    plot_confusion_matrix,
    plot_pr,
    plot_roc,
    plot_training_history,
)


def choose_device(name):
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable.")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])


def _atomic_torch_save(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", suffix=".tmp", dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        torch.save(obj, tmp_path)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _checkpoint_state(model, optimizer, scheduler, epoch, next_batch, global_step, best_score, history):
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "epoch": int(epoch),
        "next_batch": int(next_batch),
        "global_step": int(global_step),
        "best_score": None if best_score is None else float(best_score),
        "history": history,
        "rng_state": _rng_state(),
    }


def _load_checkpoint(path, model, optimizer, scheduler, device):
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    if scheduler and checkpoint.get("scheduler_state"):
        scheduler.load_state_dict(checkpoint["scheduler_state"])
    _restore_rng_state(checkpoint.get("rng_state"))
    return {
        "epoch": int(checkpoint.get("epoch", 0)),
        "next_batch": int(checkpoint.get("next_batch", 0)),
        "global_step": int(checkpoint.get("global_step", 0)),
        "best_score": checkpoint.get("best_score"),
        "history": checkpoint.get("history", []),
    }


def _epoch_loader(dataset, batch_size, num_workers, device, seed, epoch):
    generator = torch.Generator()
    generator.manual_seed(int(seed) + int(epoch))
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=True,
        generator=generator,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
    )


def _val_loader(dataset, batch_size, num_workers, device):
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(num_workers),
        pin_memory=(device.type == "cuda"),
    )


def _validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    probs, targets = [], []
    with torch.no_grad():
        for images, y in loader:
            images = images.to(device, non_blocking=True)
            y_float = y.float().view(-1, 1).to(device, non_blocking=True)
            logits = model(images)
            total_loss += float(criterion(logits, y_float).item())
            probs.extend(torch.sigmoid(logits).view(-1).cpu().numpy().tolist())
            targets.extend(y.cpu().numpy().astype(int).tolist())

    metrics = compute_classification_metrics(targets, probs)
    metrics["val_loss"] = total_loss / max(1, len(loader))
    return metrics


def _save_epoch_outputs(output_dir, history, latest_metrics=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
    plot_training_history(history, output_dir / "graphs")

    if latest_metrics:
        (output_dir / "latest_val_metrics.json").write_text(
            json.dumps(latest_metrics, indent=2), encoding="utf-8"
        )


def train(config, plugins):
    training = config["training"]
    output_dir = Path(config.get("output", {}).get("directory", "outputs"))
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    seed = int(training.get("seed", 42))
    set_seed(seed)
    device = choose_device(training.get("device", "auto"))

    datasets = plugins["datasets"]
    model = plugins["model"].model.to(device)

    batch_size = int(training["batch_size"])
    num_workers = int(training.get("num_workers", 0))
    total_epochs = int(training["epochs"])
    checkpoint_every = max(1, int(training.get("checkpoint_every_batches", 25)))
    auto_resume = bool(training.get("auto_resume", True))
    monitor = training.get("monitor", "pr_auc")

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training["learning_rate"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    start_epoch = 0
    resume_batch = 0
    global_step = 0
    best_score = None
    history = []
    latest_path = checkpoint_dir / "latest.pt"

    if auto_resume and latest_path.exists():
        print(f"resuming checkpoint: {latest_path}")
        resume = _load_checkpoint(latest_path, model, optimizer, scheduler, device)
        start_epoch = resume["epoch"]
        resume_batch = resume["next_batch"]
        global_step = resume["global_step"]
        best_score = resume["best_score"]
        history = resume["history"]
        print(
            f"resume position: epoch={start_epoch + 1}, "
            f"next_batch={resume_batch + 1}, step={global_step}"
        )
    else:
        print("starting new training run")

    val_loader = _val_loader(datasets["val"], batch_size, num_workers, device)

    for epoch in range(start_epoch, total_epochs):
        train_loader = _epoch_loader(
            datasets["train"], batch_size, num_workers, device, seed, epoch
        )

        model.train()
        train_loss = 0.0
        train_steps = 0

        for batch_index, (images, targets) in enumerate(train_loader):
            if epoch == start_epoch and batch_index < resume_batch:
                continue

            images = images.to(device, non_blocking=True)
            targets = targets.float().view(-1, 1).to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            train_loss += float(loss.item())
            train_steps += 1
            global_step += 1

            if global_step % checkpoint_every == 0:
                _atomic_torch_save(
                    _checkpoint_state(
                        model, optimizer, scheduler, epoch, batch_index + 1,
                        global_step, best_score, history
                    ),
                    latest_path,
                )

        resume_batch = 0
        train_avg = train_loss / max(1, train_steps)
        metrics = _validate(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]

        record = {
            "epoch": epoch + 1,
            "train_loss": train_avg,
            "val_loss": metrics["val_loss"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": metrics["pr_auc"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "learning_rate": current_lr,
            "device": device.type,
            "global_step": global_step,
        }
        history.append(record)

        score = metrics.get(monitor)
        if score is not None:
            scheduler.step(score)
        else:
            scheduler.step(-metrics["val_loss"])

        print(
            f"epoch {epoch + 1}/{total_epochs} | "
            f"train_loss={train_avg:.4f} | val_loss={metrics['val_loss']:.4f} | "
            f"ROC-AUC={metrics['roc_auc']} | PR-AUC={metrics['pr_auc']} | "
            f"precision={metrics['precision']:.4f} | recall={metrics['recall']:.4f} | "
            f"F1={metrics['f1']:.4f} | lr={current_lr:.2e}"
        )

        _save_epoch_outputs(output_dir, history, metrics)

        # Select best model from validation only.
        candidate = score if score is not None else -metrics["val_loss"]
        if best_score is None or candidate > best_score:
            best_score = float(candidate)
            _atomic_torch_save(
                _checkpoint_state(
                    model, optimizer, scheduler, epoch + 1, 0,
                    global_step, best_score, history
                ),
                checkpoint_dir / "best.pt",
            )
            print(f"best checkpoint updated: {checkpoint_dir / 'best.pt'}")

        _atomic_torch_save(
            _checkpoint_state(
                model, optimizer, scheduler, epoch + 1, 0,
                global_step, best_score, history
            ),
            latest_path,
        )

        if bool(training.get("save_epoch_checkpoints", True)):
            _atomic_torch_save(
                _checkpoint_state(
                    model, optimizer, scheduler, epoch + 1, 0,
                    global_step, best_score, history
                ),
                checkpoint_dir / f"epoch_{epoch + 1:03d}.pt",
            )

    _atomic_torch_save(model.state_dict(), output_dir / "model.pt")
    (output_dir / "training_summary.json").write_text(
        json.dumps(
            {
                "epochs_completed": len(history),
                "best_monitor": monitor,
                "best_score": best_score,
                "final_epoch": history[-1] if history else None,
                "device": device.type,
                "seed": seed,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"saved final model: {output_dir / 'model.pt'}")
    print(f"saved best checkpoint: {checkpoint_dir / 'best.pt'}")
