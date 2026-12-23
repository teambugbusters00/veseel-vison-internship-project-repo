import cv2
import numpy as np
import pydicom


def load_image(path: str):
    if path.lower().endswith((".dcm", ".dicom")):
        ds = pydicom.dcmread(path)
        image = ds.pixel_array.astype(np.float32)
        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            image = image.max() - image
        return image, ds

    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.astype(np.float32), None
