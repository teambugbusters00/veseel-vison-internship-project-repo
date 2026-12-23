# SIIM test mapping

The uploaded reference training script uses the same `args.dicom_dir`
for train, validation, and test dataset construction. Its default is:

`images/dicom-images-train`

Therefore, to reproduce the proven benchmark behavior exactly, this Vessel Vision
project also resolves the test CSV against:

`images/dicom-images-train`

The test CSV remains:

`data/test-rle.csv`

This is intentionally not changed to `images/dicom-images-test`, because that would
not reproduce the proven reference run.
