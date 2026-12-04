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

    def validate_dataset(self) -> dict[str, object]:
        """Audit sample alignment, class coverage, and basic image metadata."""
        expected_labels = self._class_names.keys()
        present = self.present_labels
        unexpected = sorted(present - expected_labels)
        missing = sorted(expected_labels - present)
        images = self._dataset.images
        labels = self._dataset.labels
        aligned = len(images) == len(labels)

        return {
            "n_samples": self._dataset.n_samples,
            "image_shape": self.image_shape,
            "dtype": str(images.dtype),
            "labels_aligned": aligned,
            "present_labels": sorted(present),
            "missing_labels": missing,
            "unexpected_labels": unexpected,
            "label_domain_valid": len(unexpected) == 0,
            "all_classes_present": len(missing) == 0,
            "pixel_min": int(images.min()) if len(images) > 0 else 0,
            "pixel_max": int(images.max()) if len(images) > 0 else 0,
            "is_valid": aligned and len(unexpected) == 0,
        }

    def label_counts(self) -> pd.DataFrame:
        """Return sample counts and percentages grouped by label."""
        labels_series = pd.Series(self._dataset.labels.astype(int), name="label")
        counts = labels_series.value_counts().sort_index()
        total = max(len(labels_series), 1)
        rows = [
            {
                "label": int(label),
                "class_name": self._class_names.get(int(label), f"Class {int(label)}"),
                "count": int(count),
                "percentage": float(count) * 100.0 / total,
            }
            for label, count in counts.items()
        ]
        return pd.DataFrame(rows)

    def sample_images_per_class(
        self,
        samples_per_class: int = 1,
        seed: int = 42,
    ) -> dict[int, NDArray[np.uint8]]:
        """Sample representative images per class using a fixed random seed."""
        if samples_per_class < 1:
            raise ValueError("samples_per_class must be at least 1")

        rng = np.random.default_rng(seed)
        sampled: dict[int, NDArray[np.uint8]] = {}
        for label in sorted(self.present_labels):
            class_images = self._dataset.filter_by_label(label)
            count = min(samples_per_class, len(class_images))
            indices = rng.choice(len(class_images), size=count, replace=False)
            sampled[label] = class_images[np.sort(indices)]
        return sampled

    def image_features(self) -> pd.DataFrame:
        """Compute per-image brightness, std, and nonzero ratio features as a DataFrame."""
        if self._features_cache is not None:
            return self._features_cache.copy()

        images = self._dataset.images.astype(np.float64)
        height, width = self.image_shape
        mean_brightness = images.mean(axis=(1, 2))
        brightness_std = images.std(axis=(1, 2))
        nonzero_ratio = np.count_nonzero(self._dataset.images, axis=(1, 2)) / float(height * width)

        label_map_df = pd.DataFrame(
            [
                {"label": label, "class_name": name}
                for label, name in sorted(self._class_names.items())
            ]
        )
        raw_df = pd.DataFrame(
            {
                "label": self._dataset.labels.astype(int),
                "mean_brightness": mean_brightness,
                "brightness_std": brightness_std,
                "nonzero_ratio": nonzero_ratio,
            }
        )
        merged = raw_df.merge(label_map_df, on="label", how="left")
        merged = merged[["label", "class_name", *NUMERIC_FEATURE_COLUMNS]]
        self._features_cache = merged
        return merged.copy()

    def missing_value_report(self, features_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Check missing values across columns in the feature DataFrame using Pandas."""
        df = self.image_features() if features_df is None else features_df
        total = max(len(df), 1)
        missing_counts = df.isna().sum()
        return pd.DataFrame(
            {
                "column": missing_counts.index.tolist(),
                "missing_count": missing_counts.values.astype(int),
                "missing_percentage": (missing_counts.values.astype(float) * 100.0) / total,
            }
        )

    def class_summary(self, features_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Group image features by class and aggregate descriptive statistics."""
        df = self.image_features() if features_df is None else features_df
        grouped = (
            df.groupby(["label", "class_name"], as_index=False)
            .agg(
                sample_count=("label", "count"),
                mean_brightness_avg=("mean_brightness", "mean"),
                mean_brightness_std=("mean_brightness", "std"),
                brightness_std_avg=("brightness_std", "mean"),
                brightness_std_std=("brightness_std", "std"),
                nonzero_ratio_avg=("nonzero_ratio", "mean"),
                nonzero_ratio_std=("nonzero_ratio", "std"),
            )
            .sort_values("label")
            .reset_index(drop=True)
        )
        return grouped

    def feature_correlations(self, features_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Compute the Pearson correlation matrix between numeric image features."""
        df = self.image_features() if features_df is None else features_df
        return df[NUMERIC_FEATURE_COLUMNS].corr(method="pearson")

    def outlier_summary(
        self,
        features_df: pd.DataFrame | None = None,
        iqr_factor: float = 1.5,
    ) -> pd.DataFrame:
        """Identify IQR-based outliers per numeric feature without mutating the dataset."""
        df = self.image_features() if features_df is None else features_df
        rows: list[dict[str, object]] = []
        total = max(len(df), 1)
        for col in NUMERIC_FEATURE_COLUMNS:
            series = df[col]
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            lower = q1 - iqr_factor * iqr
            upper = q3 + iqr_factor * iqr
            mask = (series < lower) | (series > upper)
            outlier_count = int(mask.sum())
            rows.append(
                {
                    "feature": col,
                    "q1": q1,
                    "q3": q3,
                    "iqr": iqr,
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "outlier_count": outlier_count,
                    "outlier_percentage": outlier_count * 100.0 / total,
                    "min_value": float(series.min()),
                    "max_value": float(series.max()),
                }
            )
        return pd.DataFrame(rows)

    def outlier_examples(
        self,
        feature: str = "mean_brightness",
        top_n: int = 5,
        iqr_factor: float = 1.5,
    ) -> pd.DataFrame:
        """Return the most extreme outlier rows for a given feature."""
        if feature not in NUMERIC_FEATURE_COLUMNS:
            raise ValueError(f"Unknown feature {feature!r}; expected one of {NUMERIC_FEATURE_COLUMNS}")
        df = self.image_features()
        series = df[feature]
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr
        outliers = df[(series < lower) | (series > upper)].copy()
        if outliers.empty:
            return outliers.assign(sample_index=pd.Series(dtype=int), distance_from_bound=pd.Series(dtype=float))
        outliers["sample_index"] = outliers.index.astype(int)
        outliers["distance_from_bound"] = np.where(
            outliers[feature] < lower,
            lower - outliers[feature],
            outliers[feature] - upper,
        )
        return (
            outliers.sort_values("distance_from_bound", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
