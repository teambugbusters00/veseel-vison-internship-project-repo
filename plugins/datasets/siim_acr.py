import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom
from torch.utils.data import Dataset

from core.registry import register_dataset
from plugins.preprocessing.opencv_preprocess import OpenCVMedicalPreprocessor


def _load_rle_groups(csv_path):
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    required = {"ImageId", "EncodedPixels"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"Missing required CSV columns: {missing}. "
            f"Found: {list(df.columns)}"
        )

    return df.groupby("ImageId")["EncodedPixels"].apply(list)


@lru_cache(maxsize=8)
def _build_image_map(dicom_dir):
    dicom_dir = Path(dicom_dir)
    if not dicom_dir.exists():
        raise FileNotFoundError(f"DICOM directory not found: {dicom_dir}")

    image_map = {}

    for root, _, files in os.walk(dicom_dir):
        for filename in files:
            if filename.lower().endswith(".dcm"):
                path = Path(root) / filename
                image_map[path.stem] = path

    return image_map


def _label_from_rles(rles):
    for value in rles:
        if value is None:
            continue
        value = str(value).strip()
        if value and value not in {"-1", "nan"}:
            return 1
    return 0


@register_dataset("siim_acr")
class SIIMACRDataset(Dataset):
    """
    Uses the proven reference dataset directly.

    C:/vision-segmentation_R/
      data/
        train-rle.csv
        val-rle.csv
        test-rle.csv
      images/
        dicom-images-train/
        dicom-images-test/

    Train -> dicom-images-train
    Validation -> dicom-images-train
    Test -> dicom-images-test
    """

    def __init__(self, config, prep_config, split="train"):
        self.root = Path(config["root"])
        self.preprocess = OpenCVMedicalPreprocessor(prep_config)
        self.split = split

        csv_key = {
            "train": "train_csv",
            "val": "val_csv",
            "test": "test_csv",
        }[split]

        # Reference-compatible behavior: the old project passes
        # images/dicom-images-train to all three Dataset loaders.
        image_key = "image_dir_train"

        csv_path = self.root / config[csv_key]
        dicom_dir = self.root / config[image_key]

        self.mask_data = _load_rle_groups(csv_path)
        self.image_map = _build_image_map(str(dicom_dir))

        self.ids = [
            image_id
            for image_id in self.mask_data.index
            if image_id in self.image_map
        ]

        self.missing = [
            image_id
            for image_id in self.mask_data.index
            if image_id not in self.image_map
        ]

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        image_id = self.ids[index]
        image_path = self.image_map[image_id]
        rles = self.mask_data[image_id]

        ds = pydicom.dcmread(image_path)
        image = ds.pixel_array.astype(np.float32)

        if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
            image = image.max() - image

        image = self.preprocess(image)
        target = _label_from_rles(rles)

        return image, target

    def class_counts(self):
        positive = sum(
            _label_from_rles(self.mask_data[image_id])
            for image_id in self.ids
        )
        total = len(self.ids)
        return {
            "total": total,
            "positive": int(positive),
            "negative": int(total - positive),
        }

    def scan_readability(self, max_items=16):
        if not self.ids:
            return []

        count = len(self.ids)
        if max_items is None or max_items <= 0 or max_items >= count:
            indexes = range(count)
        else:
            step = max(1, count // max_items)
            indexes = list(range(0, count, step))[:max_items]

        bad = []

        for index in indexes:
            image_id = self.ids[index]
            try:
                ds = pydicom.dcmread(self.image_map[image_id])
                if ds.pixel_array.size == 0:
                    bad.append(image_id)
            except Exception:
                bad.append(image_id)

        return bad
