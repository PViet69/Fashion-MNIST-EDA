"""Exploratory data analysis utilities for Fashion-MNIST datasets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .dataset import ImageDataset

CLASS_NAMES: dict[int, str] = {
    0: "T-shirt/top",
    1: "Trouser",
    2: "Pullover",
    3: "Dress",
    4: "Coat",
    5: "Sandal",
    6: "Shirt",
    7: "Sneaker",
    8: "Bag",
    9: "Ankle boot",
}

NUMERIC_FEATURE_COLUMNS: list[str] = [
    "mean_brightness",
    "brightness_std",
    "nonzero_ratio",
]


class ImageAnalyzer:
    """Analyze a Fashion-MNIST ImageDataset with NumPy and Pandas."""

    def __init__(
        self,
        dataset: ImageDataset,
        class_names: dict[int, str] | None = None,
    ) -> None:
        self._dataset = dataset
        self._class_names: dict[int, str] = dict(CLASS_NAMES if class_names is None else class_names)
        self._features_cache: pd.DataFrame | None = None

    @property
    def dataset(self) -> ImageDataset:
        """Return the underlying ImageDataset reference."""
        return self._dataset

    @property
    def class_names(self) -> dict[int, str]:
        """Return a copy of the label-to-name mapping."""
        return dict(self._class_names)

    @property
    def image_shape(self) -> tuple[int, int]:
        """Return the (height, width) shape of images in the dataset."""
        return self._dataset.image_shape

    @property
    def present_labels(self) -> set[int]:
        """Return the set of unique integer labels present in the dataset."""
        return {int(label) for label in np.unique(self._dataset.labels)}
