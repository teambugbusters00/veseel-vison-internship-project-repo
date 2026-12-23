from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent
cfg = yaml.safe_load((ROOT / "configs" / "default.yaml").read_text(encoding="utf-8"))

required_files = [
    "train.py",
    "preflight.py",
    "evaluate.py",
    "core/registry.py",
    "core/load_plugins.py",
    "core/pipeline.py",
    "plugins/datasets/siim_acr.py",
    "plugins/models/densenet121.py",
    "plugins/preprocessing/opencv_preprocess.py",
    "quality_check.py",
]

missing = [p for p in required_files if not (ROOT / p).exists()]
if missing:
    raise SystemExit(f"Missing project files: {missing}")

dataset = cfg["dataset"]
for key in [
    "root",
    "train_csv",
    "val_csv",
    "test_csv",
    "image_dir_train",
    "image_dir_test",
]:
    if key not in dataset:
        raise SystemExit(f"Missing dataset config key: {key}")

if dataset["root"] != "data/raw/nothing":
    raise SystemExit("Dataset root is not data/raw/nothing")

for rel in ["plugins/datasets/siim_acr.py"]:
    text = (ROOT / rel).read_text(encoding="utf-8")
    if "image_dir_train" not in text or "image_dir_test" not in text:
        raise SystemExit("SIIM plugin does not support train/test image directory keys")

print("STATIC PROJECT CHECK: PASS")
print("Dataset root: data/raw/nothing")
print("Train CSV: data/train-rle.csv")
print("Val CSV: data/val-rle.csv")
print("Test CSV: data/test-rle.csv")
print("Train images: images/dicom-images-train")
print("Test images: images/dicom-images-test")
print("Training: NOT RUN")
