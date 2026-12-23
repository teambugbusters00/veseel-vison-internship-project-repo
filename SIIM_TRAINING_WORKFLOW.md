# Vessel Vision SIIM-ACR training workflow

Target development machine:
- NVIDIA GeForce GTX 1650 with Max-Q Design
- 4 GB VRAM
- PyTorch 2.11.0+cu128
- CUDA reported by PyTorch: 12.8
- torch.cuda.is_available(): True

First-run settings: batch_size=4, num_workers=0, epochs=3, seed=42, device=auto.

Fixed splits are expected:
data/raw/siim/train.csv
data/raw/siim/val.csv
data/raw/siim/test.csv
data/raw/siim/train-rle.csv
data/raw/siim/dicom-images-train/

Original DICOM files stay untouched. Resizing occurs during loading.

The dataset is lazy-loaded. It is not copied into RAM all at once.

Run this before training:
python preflight.py --config configs/default.yaml

The preflight prints:
- CUDA and selected device
- GPU name / VRAM / Torch CUDA version
- train/val/test counts
- positive/negative counts and percentages (via counts)
- missing DICOM files
- unreadable DICOM files
- first batch tensor shape
- forward-pass shape
- one-batch loss

Training:
python train.py --config configs/default.yaml

Final evaluation:
python evaluate.py --config configs/default.yaml --weights outputs/model.pt

Do not use test metrics to tune the model. The test set is for final evaluation only.

SIIM-ACR is a pneumothorax dataset, so this example is binary pneumothorax classification.
