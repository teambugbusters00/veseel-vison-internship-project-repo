# Drop-in dataset

You do NOT need to edit Python files.

Put your existing dataset folder contents here:

```text
vessel_vision_ml/
└── data/
    └── raw/
        └── nothing/
            ├── data/
            │   ├── train-rle.csv
            │   ├── val-rle.csv
            │   └── test-rle.csv
            ├── images/
            │   ├── dicom-images-train/
            │   ├── dicom-images-test/
            │   └── AUDIT_REPORT.md
            └── aligned_dataset/
                ├── images/
                └── masks/
```

The project configuration already points to:

```yaml
dataset:
  root: data/raw/nothing
```

Then run:

```bash
python preflight.py --config configs/default.yaml
```

Do not run training until preflight finishes with `READY FOR TRAINING`.
