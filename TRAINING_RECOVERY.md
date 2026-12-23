# Training recovery and preflight behavior

## Preflight

The preflight is intentionally not a full dataset validator.

It does:
1. One filesystem index pass per image directory.
2. Checks that every CSV ImageId has a matching file.
3. Decodes only a small configurable sample (`max_scan_items`, default 16).
4. Builds one batch.
5. Runs one model forward pass and loss calculation.

It does NOT decode every DICOM before training.

## Training checkpoints

The training loop saves:

```text
outputs/
├── model.pt
├── history.json
└── checkpoints/
    ├── latest.pt
    ├── best.pt
    ├── epoch_001.pt
    └── ...
```

`latest.pt` contains:
- model weights
- optimizer state
- epoch position
- next batch position
- global step
- best validation loss
- training history
- RNG state

Checkpoints are written atomically so a partially written file is less likely after power loss.

## Resume after laptop shutdown

`auto_resume: true` is enabled by default.

Run the same command again:

```powershell
python train.py --config configs/default.yaml
```

If `outputs/checkpoints/latest.pt` exists, training resumes from that checkpoint.

`checkpoint_every_batches: 5` means a sudden shutdown can lose at most the work since the last checkpoint. Reduce it to `1` if maximum recovery precision is more important than disk-write overhead.

## Starting from scratch

Set:

```yaml
training:
  auto_resume: false
```

or remove the existing `outputs/checkpoints/latest.pt` before starting a fresh experiment.

## Experiment integrity

The test set is not used by the training loop. Validation is used only for monitoring.
Do not use final test metrics to change hyperparameters and continue the same experiment.
