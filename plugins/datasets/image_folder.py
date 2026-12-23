from collections import Counter
from pathlib import Path

import cv2
import torch
from torch.utils.data import Dataset

from core.registry import register_dataset
from plugins.preprocessing.opencv_preprocess import OpenCVMedicalPreprocessor


@register_dataset("image_folder")
class ImageFolderDataset(Dataset):
    """
    Generic binary image-classification dataset for a normal/abnormal
    folder layout, one subfolder per split:

        <root>/<split_dir>/normal/*
        <root>/<split_dir>/abnormal/*

    Config keys (dataset section of configs/default.yaml):
        root: base folder
        split_dir_train / split_dir_val / split_dir_test: subfolder name
          for that split (defaults to "train" / "val" / "test")

    Implements the same minimal interface the SIIM plugin exposes
    (class_counts / missing / scan_readability) so it can also be
    driven through preflight.py without special-casing.
    """

    def __init__(self, config, prep_config, split="train"):
        self.root = Path(config["root"])
        self.preprocess = OpenCVMedicalPreprocessor(prep_config)
        self.split = split

        split_dir = config.get(f"split_dir_{split}", split)
        folder_root = self.root / split_dir

        self.items = []
        self.missing = []  # every listed file exists by construction
        for label, name in enumerate(["normal", "abnormal"]):
            folder = folder_root / name
            if not folder.is_dir():
                continue
            for file in sorted(folder.iterdir()):
                if file.is_file():
                    self.items.append((file, label))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, label = self.items[index]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {path}")
        image = self.preprocess(image)
        return image, label

    def class_counts(self):
        counts = Counter(label for _, label in self.items)
        return {
            "total": len(self.items),
            "positive": counts.get(1, 0),
            "negative": counts.get(0, 0),
        }

    def scan_readability(self):
        bad = []
        for path, _ in self.items:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None or image.size == 0:
                bad.append(str(path))
        return bad
