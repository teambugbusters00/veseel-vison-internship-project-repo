# SIIM dataset compatibility

This plugin was aligned to the uploaded proven reference implementation.

Reference semantics:
- Group each CSV by `ImageId` and collect `EncodedPixels` as a list.
- Recursively walk the appropriate DICOM directory once.
- Index `.dcm` files using `path.stem`.
- Keep `ImageId`s that exist in the image index.
- Train -> `dicom-images-train`
- Validation -> `dicom-images-train`
- Test -> `dicom-images-test`
- Negative label -> RLE values are only empty / `-1`.
- Positive label -> at least one RLE value is not empty / `-1`.

Reference benchmark counts from the user's previously successful project:
- train: 10,675 total; 2,379 positive; 8,296 negative; 0 missing
- validation: 854 total; 172 positive; 682 negative; 0 missing
- test: 854 total; 174 positive; 680 negative; 0 missing

The plugin should reproduce these counts on the same dataset before model training.
