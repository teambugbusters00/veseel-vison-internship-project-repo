# Reference dataset path

This project intentionally uses the already-proven dataset from:

C:/vision-segmentation_R

Do not copy or reorganize the DICOM dataset for this project.

Expected reference layout:

C:/vision-segmentation_R/
├── data/
│   ├── train-rle.csv
│   ├── val-rle.csv
│   └── test-rle.csv
└── images/
    ├── dicom-images-train/
    └── dicom-images-test/

Validation uses `dicom-images-train`, and test uses `dicom-images-test`.

The DenseNet project reads these original DICOMs lazily. The original dataset is never modified.
