# Vessel Vision image-quality standardization layer

This layer is a technical quality-control gate for incoming X-ray images.

It reports measurable image properties and flags obvious technical problems before AI inference.

## Image-level metrics

- Dimensions / aspect ratio
- Intensity min/max/mean/std
- Percentiles
- Dynamic range
- Black and white clipping fraction
- Laplacian variance as a blur/sharpness proxy
- Edge density
- High-frequency noise proxy
- Global contrast proxy

## Metrics that are NOT honestly inferred from a single arbitrary clinical image

True/calibrated:
- MTF
- SNR/CNR
- DQE

These require controlled acquisition, calibration frames, dose information and/or a suitable test object.

## Workflow

Incoming X-ray
-> decode and validate
-> dimension/bit-depth checks
-> clipping check
-> blur/sharpness proxy
-> noise proxy
-> contrast/content checks
-> PASS or REVIEW
-> preprocessing
-> model inference

PASS means only that the configured engineering checks passed.
It does not mean the image is diagnostically adequate and does not make a medical diagnosis.

## Standardization work required before operational use

1. Define detector and exposure protocol.
2. Collect dark and flat fields.
3. Characterize sensor noise, gain and linearity.
4. Measure MTF with a suitable test object.
5. Measure SNR/CNR with defined regions.
6. Measure DQE with controlled X-ray dose.
7. Calibrate detector-specific thresholds.
8. Validate against expert/observer assessment.
9. Verify repeatability across exposure levels and detector temperature.
