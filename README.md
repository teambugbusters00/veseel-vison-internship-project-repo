# Vessel Vision

## Modular X-ray Image-Quality, Standardization & AI Integration Framework

Vessel Vision is a research software platform for chest X-ray image analysis with a **quality-first, plugin-based architecture**.

The current software baseline uses the **SIIM-ACR Pneumothorax dataset** and **DenseNet121** to validate the end-to-end AI path. The broader research objective is to preserve the same modular pipeline when images are later produced by the proposed **scintillator + CMOS X-ray acquisition system**.

> **Research prototype only — not a clinical diagnostic system.**

---

## Project Focus

The central idea is:

```text
X-ray Image
    ↓
Image Quality / Standardization
    ↓
Preprocessing
    ↓
Model Plugin
    ↓
Prediction
    ↓
Evaluation / Reporting
```

The image-quality layer is intentionally treated as a first-class component. It provides engineering indicators such as:

- dimensions / aspect ratio
- blur / sharpness proxy
- noise proxy
- contrast proxy
- edge density
- black / white clipping
- PASS / REVIEW quality status

The current DenseNet121 experiment is a **validation workload inside the broader Vessel Vision architecture**, rather than the definition of the entire platform.

---

## Current Software Architecture

```text
                    VESSEL VISION CORE
                           │
                Plugin Loader / Registry
                           │
        ┌──────────────────┼──────────────────┐
        │                  │                  │
        ▼                  ▼                  ▼
 Dataset Plugin     Quality / Standard.   Preprocessing
        │                  │                  │
        └──────────────────┼──────────────────┘
                           │
                           ▼
                    Model Plugin
                      DenseNet121
                           │
                           ▼
                 Metrics / Visualization
                           │
                ┌──────────┴──────────┐
                ▼                     ▼
           Evaluation             Inference
          evaluate.py            predict.py
                                      │
                                      ▼
                                   app.py
```

### Target hardware architecture

The long-term Vessel Vision architecture is:

```text
X-ray Source
     ↓
Scintillator
(Gadox / GOS)
     ↓
Optical Coupling
     ↓
CMOS Sensor
     ↓
Image Acquisition / ADC
     ↓
Jetson Nano
     ↓
Image Quality Gate
     ↓
Preprocessing
     ↓
Model Plugin
     ↓
Structured Prediction
     ↓
Future Report Generation
```

The software baseline and the future hardware system use the same modular pipeline concept.

---

## Repository Structure

```text
vessel-vision/
│
├── configs/
│   ├── default.yaml
│   └── quality.yaml
│
├── core/
│   ├── load_plugins.py
│   ├── pipeline.py
│   └── registry.py
│
├── plugins/
│   ├── datasets/
│   ├── metrics/
│   ├── models/
│   ├── preprocessing/
│   └── quality/
│
├── tests/
│
├── assets/
│   ├── presenters/
│   │   ├── pranay_ugale.png
│   │   └── vijay_jangid.png
│   └── visuals/
│       └── illustrative_xray.png
│
├── doc/
│   ├── evaluation/
│   ├── graphs/
│   ├── sample_test/
│   └── research reports
│
├── app.py
├── train.py
├── evaluate.py
├── predict.py
├── preflight.py
├── quality_check.py
├── verify_project.py
├── requirements.txt
├── README.md
└── .gitignore
```

The public repository does **not** contain the full SIIM-ACR DICOM dataset.

---

## Dataset

The current experimental dataset is the **SIIM-ACR Pneumothorax dataset**.

The validated experiment uses three fixed splits:

| Split | Total | Positive | Negative |
|---|---:|---:|---:|
| Train | 10,675 | 2,379 | 8,296 |
| Validation | 854 | 172 | 682 |
| Test | 854 | 174 | 680 |

The project keeps the original DICOM files unchanged and loads image data lazily during dataset iteration.

### Expected local dataset structure

```text
nothing/
├── data/
│   ├── train-rle.csv
│   ├── val-rle.csv
│   └── test-rle.csv
│
├── images/
│   ├── dicom-images-train/
│   └── dicom-images-test/
│
└── aligned_dataset/
    ├── images/
    └── masks/
```

Validated mapping:

```text
train-rle.csv  → dicom-images-train/
val-rle.csv    → dicom-images-train/
test-rle.csv   → dicom-images-test/
```

See [`DATASET_DROP_IN.md`](DATASET_DROP_IN.md) for the full setup instructions.

---

## Installation

From the project root:

```powershell
python -m pip install -r requirements.txt
```

Verify PyTorch and CUDA:

```powershell
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'); print('Torch CUDA:', torch.version.cuda)"
```

The validated development environment used:

```text
PyTorch: 2.11.0+cu128
CUDA reported by PyTorch: 12.8
GPU baseline: NVIDIA GeForce GTX 1650 with Max-Q Design (4 GB VRAM)
```

The project supports automatic CPU / CUDA device selection.

---

## Run the Application

The main Vessel Vision dashboard is a Streamlit application.

From the project directory:

```powershell
python -m streamlit run app.py
```

The dashboard provides optional modules for:

```text
Overview
Training
Evaluation
X-ray Analysis
Architecture
About the Presenters
Options
```

### X-ray Analysis

The application can accept:

```text
DICOM
PNG
JPG / JPEG
TIFF
```

The X-ray Analysis module performs:

```text
Upload X-ray
    ↓
Image Quality Assessment
    ↓
Quality Visualization
    ↓
Detailed Quality Metrics
    ↓
Optional DenseNet121 Inference
    ↓
Prediction + Probability + Inference Time
    ↓
PDF Report Export
```

The quality gate is independent of the model prediction. A `REVIEW` status means that the image should receive additional technical/manual inspection; it does not itself mean that the model prediction is positive or negative.

---

## Preflight Verification

Before a full training experiment:

```powershell
python preflight.py --config configs/default.yaml
```

The preflight checks:

- PyTorch installation
- CUDA availability
- GPU detection
- GPU memory
- train / validation / test split
- missing DICOM files
- sampled DICOM readability
- batch creation
- tensor shape
- model forward pass
- loss calculation

A successful run ends with:

```text
READY FOR TRAINING
```

Validated baseline checks:

```text
TRAIN
total: 10675
positive: 2379
negative: 8296
missing_dicom: 0

VAL
total: 854
positive: 172
negative: 682
missing_dicom: 0

TEST
total: 854
positive: 174
negative: 680
missing_dicom: 0
```

---

## Training

Training is controlled through:

```text
configs/default.yaml
```

The validated DenseNet121 baseline used:

```yaml
training:
  epochs: 25
```

Start training:

```powershell
python train.py --config configs/default.yaml
```

The training pipeline supports checkpointing and resume behavior so an interrupted experiment can continue from saved progress.

Typical training artifacts include:

```text
outputs/
├── model.pt
├── history.csv
├── history.json
├── training_summary.json
├── latest_val_metrics.json
└── checkpoints/
    ├── latest.pt
    ├── best.pt
    └── epoch_*.pt
```

---

## Evaluation

After training, evaluate a selected checkpoint:

```powershell
python evaluate.py --config configs/default.yaml --weights outputs\model.pt
```

The evaluation workflow includes:

- ROC-AUC
- PR-AUC
- Precision
- Recall / Sensitivity
- F1-score
- Confusion Matrix
- ROC curve
- Precision-Recall curve

Because the dataset is imbalanced, accuracy is not treated as the only meaningful performance measure.

---

## Validated DenseNet121 Baseline

The current 25-epoch SIIM-ACR experiment produced:

| Metric | Result |
|---|---:|
| Test ROC-AUC | **0.9966** |
| Test PR-AUC | **0.9882** |
| Accuracy | **97.66%** |
| Precision | **94.77%** |
| Sensitivity / Recall | **93.68%** |
| Specificity | **98.68%** |
| F1-score | **94.22%** |
| NPV | **98.39%** |
| Balanced Accuracy | **96.18%** |
| MCC | **0.9275** |

Best validation checkpoint:

```text
Epoch: 24
Validation loss: 0.0299
Validation ROC-AUC: 0.9993
Validation PR-AUC: 0.9971
Validation F1: 0.9766
```

The complete training and evaluation artifacts are stored under `doc/`.

---

## Prediction

The project includes `predict.py` for single-image inference.

Example:

```powershell
python predict.py --image "path\to\your\xray.dcm"
```

For one unlabeled image, metrics such as accuracy, F1, and ROC-AUC cannot be calculated because they require ground-truth labels.

A single-image output instead focuses on:

```text
Image quality
Prediction
Probability
Inference time
```

---

## Research Outputs

The repository includes generated research evidence under:

```text
doc/
├── evaluation/
├── graphs/
├── sample_test/
└── research reports
```

These include:

- per-epoch training history
- loss curves
- ROC-AUC / PR-AUC curves
- precision / recall / F1 curves
- confusion matrix
- classification report
- evaluation metrics in CSV / JSON
- training report
- evaluation report
- sample-level quality and inference documentation

---

## Image Quality Layer

The quality layer is designed for the future detector integration.

Current engineering indicators include:

```text
Dimensions / aspect ratio
Blur / sharpness proxy
Noise proxy
Contrast proxy
Edge density
Black clipping
White clipping
PASS / REVIEW
```

These are **engineering proxies**, not substitutes for full detector characterization.

Metrics such as MTF, DQE, NPS, calibrated SNR/CNR, and detector-specific physical characterization require separate controlled experiments.

---

## Research Team

### Pranay Ugale
**Research Intern — AI Pipeline & Medical Imaging**

Current software-side focus:

- AI pipeline development
- X-ray preprocessing and image-quality standardization
- DenseNet121 training and evaluation
- single-image inference
- dashboard and visualization
- research reporting

### Vijay Jangid
**Research Contributor — Hardware & System Research**

Current hardware-side focus:

- scintillator and X-ray sensor research
- CMOS image-acquisition research
- hardware/system integration
- edge-device architecture
- research-paper and literature review

### Research Group

**VESSEL VISION Research Internship Division**

The work connects the software AI pipeline with the future hardware imaging system:

```text
Hardware / detector research
        ↓
Scintillator + CMOS acquisition
        ↓
Digital X-ray image
        ↓
Image quality / standardization
        ↓
AI pipeline
        ↓
Edge inference
```

---

## Research Scope

The current SIIM-ACR + DenseNet121 experiment is a **software-validation baseline**.

The long-term research direction is to investigate whether images generated by the proposed scintillator + CMOS imaging system provide sufficient technical quality for reliable downstream AI analysis.

Future stages include:

- custom detector validation
- detector image-quality characterization
- Jetson Nano / edge deployment
- TensorRT optimization
- lightweight model benchmarking
- future report-generation module
- broader disease/task evaluation

These future stages should be evaluated as separate experiments.

---

## Experimental Rules

To preserve research validity:

- Original DICOM files are not modified.
- Train, validation, and test splits remain fixed.
- Test data is not used for training decisions.
- Preprocessing is applied consistently across splits.
- Dataset integrity is checked before full training.
- Experiments use a fixed seed unless another seed is explicitly recorded.
- Hardware and software configuration are recorded for each experiment.
- Controlled variables should be changed one at a time between experiments.

---

## Reproducibility

Recommended sequence:

```powershell
# 1. Install
python -m pip install -r requirements.txt

# 2. Verify environment
python -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"

# 3. Preflight
python preflight.py --config configs/default.yaml

# 4. Train
python train.py --config configs/default.yaml

# 5. Evaluate
python evaluate.py --config configs/default.yaml --weights outputs\model.pt

# 6. Launch dashboard
python -m streamlit run app.py
```

---

## Disclaimer

Vessel Vision is a **research and engineering prototype**.

The current DenseNet121 experiment is a software-validation benchmark on the SIIM-ACR dataset. It does not establish clinical diagnostic performance, external generalization, or performance of the proposed custom detector.

Outputs from the application are intended for research and evaluation purposes and are **not a clinical diagnosis**.
