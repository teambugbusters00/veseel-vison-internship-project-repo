import cv2
import numpy as np
import torch

from core.registry import register_preprocessor


@register_preprocessor("opencv_medical")
class OpenCVMedicalPreprocessor:
    """
    Project-owned preprocessing plugin.

    Input:
        2-D grayscale NumPy array from a DICOM pixel_array.

    Output:
        Float32 PyTorch tensor with shape (3, H, W), normalized to [0, 1].
    """

    def __init__(self, config):
        self.size = int(config.get("image_size", 224))
        self.use_clahe = bool(config.get("clahe", True))
        self.median_kernel = int(config.get("median_kernel", 3))
        self.use_bilateral = bool(config.get("bilateral", False))

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )

    def __call__(self, image):
        image = np.asarray(image)

        if image.ndim != 2:
            if image.ndim == 3:
                image = cv2.cvtColor(image.astype(np.uint8), cv2.COLOR_BGR2GRAY)
            else:
                image = np.squeeze(image)

        image = image.astype(np.float32)

        # Convert arbitrary DICOM intensity range to uint8 for OpenCV filters.
        lo, hi = np.percentile(image, [0.5, 99.5])
        if hi <= lo:
            lo = float(image.min())
            hi = float(image.max())

        if hi > lo:
            image = np.clip((image - lo) / (hi - lo), 0.0, 1.0)
        else:
            image = np.zeros_like(image, dtype=np.float32)

        image = (image * 255.0).astype(np.uint8)

        if self.median_kernel >= 3 and self.median_kernel % 2 == 1:
            image = cv2.medianBlur(image, self.median_kernel)

        if self.use_bilateral:
            image = cv2.bilateralFilter(image, 5, 25, 25)

        if self.use_clahe:
            image = self.clahe.apply(image)

        image = cv2.resize(
            image,
            (self.size, self.size),
            interpolation=cv2.INTER_AREA,
        )

        image = image.astype(np.float32) / 255.0

        # DenseNet121 implementation expects 3 channels.
        image = np.stack([image, image, image], axis=0)

        return torch.from_numpy(image).contiguous()
