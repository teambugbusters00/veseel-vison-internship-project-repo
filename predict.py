
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pydicom
import torch
from PIL import Image

import yaml

from core.load_plugins import load_plugins
from core.pipeline import choose_device
from plugins.quality.image_quality import quality_check


def load_input(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    if path.suffix.lower() in {".dcm", ".dicom", ""}:
        try:
            ds = pydicom.dcmread(path)
            image = ds.pixel_array.astype(np.float32)
            if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
                image = image.max() - image
            return image, ds
        except Exception:
            pass

    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        image = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    return image.astype(np.float32), None


def print_report(report):
    print("=" * 58)
    print("VESSEL VISION — X-RAY ANALYSIS REPORT")
    print("=" * 58)
    print(f"Image: {report['image']['path']}")
    print(f"Dimensions: {report['image']['width']} × {report['image']['height']}")
    print("\nIMAGE QUALITY")
    for key, value in report["quality"]["metrics"].items():
        print(f"{key}: {value}")
    print(f"Quality status: {report['quality']['overall_status']}")

    print("\nMODEL")
    print(f"Model: {report['model']['name']}")
    print(f"Prediction: {report['prediction']['label']}")
    print(f"Pneumothorax probability: {report['prediction']['probability']:.4f}")
    print(f"Inference time (ms): {report['prediction']['inference_ms']:.2f}")
    print("\nNOTE: Research prototype output; not a clinical diagnosis.")
    print("=" * 58)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--weights", default="outputs/checkpoints/best.pt")
    parser.add_argument("--json", default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    device = choose_device(cfg["training"].get("device", "auto"))
    plugins = load_plugins(cfg, include_datasets=False)

    model = plugins["model"].model.to(device)
    state = torch.load(args.weights, map_location=device)
    if "model_state" in state:
        state = state["model_state"]
    model.load_state_dict(state)
    model.eval()

    image, ds = load_input(args.image)
    quality = quality_check(
        image,
        image_path=args.image,
        bit_depth=int(cfg.get("quality", {}).get("bit_depth", 12)),
        thresholds=cfg.get("quality", {}),
    )

    tensor = plugins["preprocessor"](image).unsqueeze(0).to(device)

    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        probability = float(torch.sigmoid(model(tensor)).view(-1)[0].cpu())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    report = {
        "image": {
            "path": str(Path(args.image).resolve()),
            "width": int(image.shape[1]),
            "height": int(image.shape[0]),
            "dicom": ds is not None,
        },
        "quality": quality.to_dict(),
        "model": {
            "name": cfg["model"]["name"],
            "weights": str(Path(args.weights).resolve()),
            "device": str(device),
        },
        "prediction": {
            "label": "Positive" if probability >= 0.5 else "Negative",
            "probability": probability,
            "inference_ms": elapsed_ms,
        },
    }

    print_report(report)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"saved report: {args.json}")


if __name__ == "__main__":
    main()
