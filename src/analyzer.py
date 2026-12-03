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

EXPECTED_LABELS: set[int] = set(CLASS_NAMES.keys())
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
        """Validate dataset dimensions, label domain, alignment, and numeric integrity."""
        expected_set = set(self._class_names.keys())
        present = self.present_labels
        unexpected = sorted(present - expected_set)
        missing = sorted(expected_set - present)
        images = self._dataset.images
        labels = self._dataset.labels

        aligned = len(images) == len(labels)
        expected_shape = self.image_shape == (28, 28)
        finite_images = bool(np.isfinite(images).all())
        valid_pixel_range = bool(images.min() >= 0 and images.max() <= 255) if len(images) > 0 else True

        return {
            "n_samples": self._dataset.n_samples,
            "image_shape": self.image_shape,
            "dtype": str(images.dtype),
            "labels_aligned": aligned,
            "expected_shape_28x28": expected_shape,
            "present_labels": sorted(present),
            "missing_labels": missing,
            "unexpected_labels": unexpected,
            "label_domain_valid": len(unexpected) == 0,
            "all_classes_present": len(missing) == 0,
            "finite_pixels": finite_images,
            "pixel_range_valid": valid_pixel_range,
            "pixel_min": int(images.min()) if len(images) > 0 else 0,
            "pixel_max": int(images.max()) if len(images) > 0 else 0,
            "is_valid": (
                aligned
                and expected_shape
                and len(unexpected) == 0
                and finite_images
                and valid_pixel_range
            ),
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

    def pixel_histogram(
        self,
        bins: int = 32,
        normalized: bool = False,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Compute histogram counts and bin edges over all pixel values."""
        pixels = self._dataset.images.astype(np.float64)
        value_range = (0.0, 1.0) if normalized else (0.0, 255.0)
        if normalized:
            pixels = pixels / 255.0
        counts, edges = np.histogram(pixels.ravel(), bins=bins, range=value_range)
        return counts.astype(np.int64), edges.astype(np.float64)

    def class_pixel_stats(
        self,
        normalized: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int]]:
        """Compute per-class mean and std 28x28 images in sorted label order."""
        labels = sorted(self.present_labels)
        scale = 255.0 if normalized else 1.0
        mean_list: list[NDArray[np.float64]] = []
        std_list: list[NDArray[np.float64]] = []
        for label in labels:
            class_imgs = self._dataset.filter_by_label(label).astype(np.float64) / scale
            mean_list.append(class_imgs.mean(axis=0))
            std_list.append(class_imgs.std(axis=0))
        return np.stack(mean_list, axis=0), np.stack(std_list, axis=0), labels

    def class_mean_images(self, normalized: bool = False) -> dict[int, NDArray[np.float64]]:
        """Return a dict mapping each class label to its mean 28x28 image."""
        means, _, labels = self.class_pixel_stats(normalized=normalized)
        return {label: means[idx] for idx, label in enumerate(labels)}

    def class_std_images(self, normalized: bool = False) -> dict[int, NDArray[np.float64]]:
        """Return a dict mapping each class label to its pixelwise std 28x28 image."""
        _, stds, labels = self.class_pixel_stats(normalized=normalized)
        return {label: stds[idx] for idx, label in enumerate(labels)}

    def centroid_distance_matrix(self, normalized: bool = True) -> pd.DataFrame:
        """Compute pairwise Euclidean distances between class mean images."""
        means, _, labels = self.class_pixel_stats(normalized=normalized)
        flat = means.reshape(len(labels), -1)
        diff = flat[:, None, :] - flat[None, :, :]
        distances = np.linalg.norm(diff, axis=2)
        names = [self._class_names.get(label, f"Class {label}") for label in labels]
        return pd.DataFrame(distances, index=names, columns=names)

    def confusable_class_pairs(
        self,
        top_n: int = 5,
        normalized: bool = True,
    ) -> pd.DataFrame:
        """Return the closest distinct class pairs ranked by Euclidean centroid distance."""
        means, _, labels = self.class_pixel_stats(normalized=normalized)
        flat = means.reshape(len(labels), -1)
        diff = flat[:, None, :] - flat[None, :, :]
        distances = np.linalg.norm(diff, axis=2)

        pairs: list[dict[str, object]] = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                label_a = labels[i]
                label_b = labels[j]
                pairs.append(
                    {
                        "label_a": label_a,
                        "class_a": self._class_names.get(label_a, f"Class {label_a}"),
                        "label_b": label_b,
                        "class_b": self._class_names.get(label_b, f"Class {label_b}"),
                        "euclidean_distance": float(distances[i, j]),
                    }
                )
        pairs_df = pd.DataFrame(pairs).sort_values("euclidean_distance", ascending=True)
        return pairs_df.head(top_n).reset_index(drop=True)

    def eda_insights(self) -> dict[str, str]:
        """Generate concise 1-2 sentence observations for Overview and EDA figures."""
        counts_df = self.label_counts()
        summary_df = self.class_summary()
        corr_df = self.feature_correlations()
        outliers_df = self.outlier_summary()
        pairs_df = self.confusable_class_pairs(top_n=3, normalized=True)

        min_count = int(counts_df["count"].min())
        max_count = int(counts_df["count"].max())
        balance_note = (
            f"Mỗi lớp có đúng {min_count:,} mẫu, dữ liệu cân bằng hoàn toàn giữa {len(counts_df)} lớp."
            if min_count == max_count
            else f"Số mẫu giữa các lớp dao động từ {min_count:,} đến {max_count:,} mẫu."
        )

        brightest_row = summary_df.loc[summary_df["mean_brightness_avg"].idxmax()]
        darkest_row = summary_df.loc[summary_df["mean_brightness_avg"].idxmin()]

        zero_ratio = float(np.mean(self._dataset.images == 0) * 100.0)
        bright_ratio = float(np.mean(self._dataset.images >= 200) * 100.0)

        top_outlier = outliers_df.loc[outliers_df["outlier_percentage"].idxmax()]

        corr_mb_nz = float(corr_df.loc["mean_brightness", "nonzero_ratio"])
        corr_mb_std = float(corr_df.loc["mean_brightness", "brightness_std"])

        top_pair = pairs_df.iloc[0]
        second_pair = pairs_df.iloc[1] if len(pairs_df) > 1 else top_pair

        return {
            "sample_grid": (
                f"Ảnh mẫu đại diện đủ {len(counts_df)} lớp trang phục với kích thước {self.image_shape[0]}×{self.image_shape[1]} "
                "nền tối (giá trị 0) và vật thể sáng ở trung tâm. Các nhóm áo (T-shirt/top, Pullover, Coat, Shirt) có đường nét khá tương đồng."
            ),
            "label_distribution": (
                f"{balance_note} Điều này giúp đánh giá độ chính xác (accuracy) không bị lệch bởi mất cân bằng lớp."
            ),
            "pixel_histogram": (
                f"Có khoảng {zero_ratio:.1f}% pixel mang giá trị nền 0 (đen tuyệt đối), trong khi khoảng {bright_ratio:.1f}% pixel sáng mạnh (≥ 200). "
                "Phân bố lệch mạnh về 0 phản ánh đặc trưng ảnh sản phẩm tách nền của Fashion-MNIST."
            ),
            "feature_boxplots": (
                f"Lớp sáng nhất là {brightest_row['class_name']} (độ sáng TB {brightest_row['mean_brightness_avg']:.1f}) và tối nhất là "
                f"{darkest_row['class_name']} ({darkest_row['mean_brightness_avg']:.1f}). "
                f"Đặc trưng {top_outlier['feature']} có tỷ lệ ngoại lai cao nhất ({top_outlier['outlier_percentage']:.2f}%), được giữ nguyên khi đánh giá mô hình."
            ),
            "correlation_heatmap": (
                f"Độ sáng trung bình và tỷ lệ pixel khác 0 tương quan dương mạnh (r = {corr_mb_nz:.2f}), còn với độ lệch chuẩn độ sáng có r = {corr_mb_std:.2f}. "
                "Các trang phục phủ nhiều diện tích khung hình thường vừa sáng trung bình cao vừa có nhiều pixel khác 0."
            ),
            "class_pixel_stats": (
                "Ảnh trung bình làm nổi rõ hình dáng đặc trưng của từng lớp như ống quần Trouser, quai Bag hay cổ giày Ankle boot. "
                "Ảnh độ lệch chuẩn tập trung biên độ lớn ở viền ngoài và tay áo/quai túi, nơi hình dáng biến thiên nhiều nhất giữa các mẫu."
            ),
            "centroid_distance": (
                f"Cặp lớp có ảnh trung bình gần nhau nhất là {top_pair['class_a']}–{top_pair['class_b']} "
                f"(d = {top_pair['euclidean_distance']:.2f}), tiếp theo là {second_pair['class_a']}–{second_pair['class_b']} "
                f"(d = {second_pair['euclidean_distance']:.2f}). Đây là các cặp lớp được dự đoán dễ bị phân loại nhầm nhất."
            ),
        }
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

    def pixel_histogram(
        self,
        bins: int = 32,
        normalized: bool = False,
    ) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
        """Compute histogram counts and bin edges over all pixel values."""
        pixels = self._dataset.images.astype(np.float64)
        value_range = (0.0, 1.0) if normalized else (0.0, 255.0)
        if normalized:
            pixels = pixels / 255.0
        counts, edges = np.histogram(pixels.ravel(), bins=bins, range=value_range)
        return counts.astype(np.int64), edges.astype(np.float64)

    def class_pixel_stats(
        self,
        normalized: bool = False,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], list[int]]:
        """Compute per-class mean and std 28x28 images in sorted label order."""
        labels = sorted(self.present_labels)
        scale = 255.0 if normalized else 1.0
        mean_list: list[NDArray[np.float64]] = []
        std_list: list[NDArray[np.float64]] = []
        for label in labels:
            class_imgs = self._dataset.filter_by_label(label).astype(np.float64) / scale
            mean_list.append(class_imgs.mean(axis=0))
            std_list.append(class_imgs.std(axis=0))
        return np.stack(mean_list, axis=0), np.stack(std_list, axis=0), labels

    def class_mean_images(self, normalized: bool = False) -> dict[int, NDArray[np.float64]]:
        """Return a dict mapping each class label to its mean 28x28 image."""
        means, _, labels = self.class_pixel_stats(normalized=normalized)
        return {label: means[idx] for idx, label in enumerate(labels)}

    def class_std_images(self, normalized: bool = False) -> dict[int, NDArray[np.float64]]:
        """Return a dict mapping each class label to its pixelwise std 28x28 image."""
        _, stds, labels = self.class_pixel_stats(normalized=normalized)
        return {label: stds[idx] for idx, label in enumerate(labels)}

    def centroid_distance_matrix(self, normalized: bool = True) -> pd.DataFrame:
        """Compute pairwise Euclidean distances between class mean images."""
        means, _, labels = self.class_pixel_stats(normalized=normalized)
        flat = means.reshape(len(labels), -1)
        diff = flat[:, None, :] - flat[None, :, :]
        distances = np.linalg.norm(diff, axis=2)
        names = [self._class_names.get(label, f"Class {label}") for label in labels]
        return pd.DataFrame(distances, index=names, columns=names)

    def confusable_class_pairs(
        self,
        top_n: int = 5,
        normalized: bool = True,
    ) -> pd.DataFrame:
        """Return the closest distinct class pairs ranked by Euclidean centroid distance."""
        means, _, labels = self.class_pixel_stats(normalized=normalized)
        flat = means.reshape(len(labels), -1)
        diff = flat[:, None, :] - flat[None, :, :]
        distances = np.linalg.norm(diff, axis=2)

        pairs: list[dict[str, object]] = []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                label_a = labels[i]
                label_b = labels[j]
                pairs.append(
                    {
                        "label_a": label_a,
                        "class_a": self._class_names.get(label_a, f"Class {label_a}"),
                        "label_b": label_b,
                        "class_b": self._class_names.get(label_b, f"Class {label_b}"),
                        "euclidean_distance": float(distances[i, j]),
                    }
                )
        pairs_df = pd.DataFrame(pairs).sort_values("euclidean_distance", ascending=True)
        return pairs_df.head(top_n).reset_index(drop=True)

    def eda_insights(self) -> dict[str, str]:
        """Generate concise 1-2 sentence observations for Overview and EDA figures."""
        counts_df = self.label_counts()
        summary_df = self.class_summary()
        corr_df = self.feature_correlations()
        outliers_df = self.outlier_summary()
        pairs_df = self.confusable_class_pairs(top_n=3, normalized=True)

        min_count = int(counts_df["count"].min())
        max_count = int(counts_df["count"].max())
        balance_note = (
            f"Mỗi lớp có đúng {min_count:,} mẫu, dữ liệu cân bằng hoàn toàn giữa {len(counts_df)} lớp."
            if min_count == max_count
            else f"Số mẫu giữa các lớp dao động từ {min_count:,} đến {max_count:,} mẫu."
        )

        brightest_row = summary_df.loc[summary_df["mean_brightness_avg"].idxmax()]
        darkest_row = summary_df.loc[summary_df["mean_brightness_avg"].idxmin()]

        zero_ratio = float(np.mean(self._dataset.images == 0) * 100.0)
        bright_ratio = float(np.mean(self._dataset.images >= 200) * 100.0)

        top_outlier = outliers_df.loc[outliers_df["outlier_percentage"].idxmax()]

        corr_mb_nz = float(corr_df.loc["mean_brightness", "nonzero_ratio"])
        corr_mb_std = float(corr_df.loc["mean_brightness", "brightness_std"])

        top_pair = pairs_df.iloc[0]
        second_pair = pairs_df.iloc[1] if len(pairs_df) > 1 else top_pair

        return {
            "sample_grid": (
                f"Ảnh mẫu đại diện đủ {len(counts_df)} lớp trang phục với kích thước {self.image_shape[0]}×{self.image_shape[1]} "
                "nền tối (giá trị 0) và vật thể sáng ở trung tâm. Các nhóm áo (T-shirt/top, Pullover, Coat, Shirt) có đường nét khá tương đồng."
            ),
            "label_distribution": (
                f"{balance_note} Điều này giúp đánh giá độ chính xác (accuracy) không bị lệch bởi mất cân bằng lớp."
            ),
            "pixel_histogram": (
                f"Có khoảng {zero_ratio:.1f}% pixel mang giá trị nền 0 (đen tuyệt đối), trong khi khoảng {bright_ratio:.1f}% pixel sáng mạnh (≥ 200). "
                "Phân bố lệch mạnh về 0 phản ánh đặc trưng ảnh sản phẩm tách nền của Fashion-MNIST."
            ),
            "feature_boxplots": (
                f"Lớp sáng nhất là {brightest_row['class_name']} (độ sáng TB {brightest_row['mean_brightness_avg']:.1f}) và tối nhất là "
                f"{darkest_row['class_name']} ({darkest_row['mean_brightness_avg']:.1f}). "
                f"Đặc trưng {top_outlier['feature']} có tỷ lệ ngoại lai cao nhất ({top_outlier['outlier_percentage']:.2f}%), được giữ nguyên khi đánh giá mô hình."
            ),
            "correlation_heatmap": (
                f"Độ sáng trung bình và tỷ lệ pixel khác 0 tương quan dương mạnh (r = {corr_mb_nz:.2f}), còn với độ lệch chuẩn độ sáng có r = {corr_mb_std:.2f}. "
                "Các trang phục phủ nhiều diện tích khung hình thường vừa sáng trung bình cao vừa có nhiều pixel khác 0."
            ),
            "class_pixel_stats": (
                "Ảnh trung bình làm nổi rõ hình dáng đặc trưng của từng lớp như ống quần Trouser, quai Bag hay cổ giày Ankle boot. "
                "Ảnh độ lệch chuẩn tập trung biên độ lớn ở viền ngoài và tay áo/quai túi, nơi hình dáng biến thiên nhiều nhất giữa các mẫu."
            ),
            "centroid_distance": (
                f"Cặp lớp có ảnh trung bình gần nhau nhất là {top_pair['class_a']}–{top_pair['class_b']} "
                f"(d = {top_pair['euclidean_distance']:.2f}), tiếp theo là {second_pair['class_a']}–{second_pair['class_b']} "
                f"(d = {second_pair['euclidean_distance']:.2f}). Đây là các cặp lớp được dự đoán dễ bị phân loại nhầm nhất."
            ),
        }
