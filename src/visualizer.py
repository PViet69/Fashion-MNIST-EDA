"""Matplotlib figure generators for Fashion-MNIST analysis."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.typing import NDArray

from .analyzer import CLASS_NAMES, NUMERIC_FEATURE_COLUMNS


def plot_sample_grid(
    samples_by_label: dict[int, NDArray[np.uint8]],
    class_names: dict[int, str] | None = None,
    title: str = "Ảnh mẫu đại diện theo 10 lớp Fashion-MNIST",
) -> Figure:
    """Plot a grid of representative sample images across all classes."""
    names = CLASS_NAMES if class_names is None else class_names
    labels = sorted(samples_by_label.keys())
    n_classes = len(labels)
    n_cols = min(5, max(n_classes, 1))
    n_rows = int(np.ceil(n_classes / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.8 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    im = None
    for idx, label in enumerate(labels):
        ax = axes_flat[idx]
        imgs = samples_by_label[label]
        sample_img = imgs[0] if imgs.ndim == 3 else imgs
        im = ax.imshow(sample_img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{label}: {names.get(label, f'Class {label}')}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Cột pixel (px)", fontsize=8)
        ax.set_ylabel("Hàng pixel (px)", fontsize=8)
        ax.tick_params(labelsize=7)

    for idx in range(n_classes, len(axes_flat)):
        axes_flat[idx].axis("off")

    if im is not None:
        cbar = fig.colorbar(im, ax=axes_flat.tolist(), shrink=0.82, pad=0.02)
        cbar.set_label("Cường độ pixel (0–255)", fontsize=9)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    return fig


def plot_label_distribution(
    counts_df: pd.DataFrame,
    title: str = "Phân bố số lượng ảnh theo từng lớp",
) -> Figure:
    """Plot a bar chart showing sample count per Fashion-MNIST class."""
    fig, ax = plt.subplots(figsize=(10, 4.8))
    x_positions = np.arange(len(counts_df))
    labels = [f"{int(r.label)}: {r.class_name}" for r in counts_df.itertuples()]
    counts = counts_df["count"].to_numpy()

    bars = ax.bar(x_positions, counts, color="#2E6F95", edgecolor="#1B435D", alpha=0.9, label="Số ảnh")
    ax.set_xticks(x_positions)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_xlabel("Lớp trang phục", fontsize=10)
    ax.set_ylabel("Số lượng ảnh (mẫu)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")

    max_height = max(counts.max(), 1)
    ax.set_ylim(0, max_height * 1.15)
    for bar, count in zip(bars, counts):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + max_height * 0.02,
            f"{int(count):,}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    fig.tight_layout()
    return fig


def plot_pixel_histogram(
    images: NDArray[np.uint8] | NDArray[np.floating],
    normalized: bool = False,
    bins: int = 32,
    title: str = "Phân bố cường độ giá trị pixel toàn tập ảnh",
) -> Figure:
    """Plot a histogram of pixel intensity values."""
    pixels = images.astype(np.float64)
    if normalized and pixels.max() > 1.0:
        pixels = pixels / 255.0
    value_range = (0.0, 1.0) if normalized else (0.0, 255.0)
    unit = "Cường độ pixel chuẩn hóa [0, 1]" if normalized else "Cường độ pixel (0–255)"

    counts, edges = np.histogram(pixels.ravel(), bins=bins, range=value_range)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = np.diff(edges) * 0.92
    density_pct = counts * 100.0 / max(counts.sum(), 1)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(centers, density_pct, width=widths, color="#3D85C6", edgecolor="#1C4587", alpha=0.85, label="Tỷ lệ pixel (%)")
    ax.set_xlabel(unit, fontsize=10)
    ax.set_ylabel("Tỷ lệ pixel (%)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_feature_boxplots(
    features_df: pd.DataFrame,
    title: str = "Phân bố và ngoại lai các đặc trưng ảnh theo từng lớp (Boxplot)",
) -> Figure:
    """Plot per-class boxplots for brightness mean, brightness std, and nonzero ratio."""
    feature_meta = [
        ("mean_brightness", "Độ sáng trung bình (0–255)"),
        ("brightness_std", "Độ lệch chuẩn độ sáng (0–255)"),
        ("nonzero_ratio", "Tỷ lệ pixel khác 0 (0–1)"),
    ]
    ordered_classes = (
        features_df[["label", "class_name"]]
        .drop_duplicates()
        .sort_values("label")
    )
    class_labels = [f"{int(r.label)}: {r.class_name}" for r in ordered_classes.itertuples()]
    label_ids = ordered_classes["label"].tolist()

    fig, axes = plt.subplots(3, 1, figsize=(11, 10.5), sharex=True)
    for ax, (col, ylabel) in zip(axes, feature_meta):
        grouped_values = [
            features_df.loc[features_df["label"] == lid, col].to_numpy()
            for lid in label_ids
        ]
        bp = ax.boxplot(
            grouped_values,
            patch_artist=True,
            flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.35, "markerfacecolor": "#D95F02"},
            medianprops={"color": "#111111", "linewidth": 1.5},
        )
        for patch in bp["boxes"]:
            patch.set_facecolor("#7FB3D5")
            patch.set_alpha(0.75)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    axes[-1].set_xticks(np.arange(1, len(class_labels) + 1))
    axes[-1].set_xticklabels(class_labels, rotation=30, ha="right", fontsize=9)
    axes[-1].set_xlabel("Lớp trang phục", fontsize=10)
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    return fig


def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    title: str = "Ma trận tương quan Pearson giữa các đặc trưng ảnh",
) -> Figure:
    """Plot an annotated Pearson correlation heatmap."""
    display_labels = {
        "mean_brightness": "Độ sáng TB",
        "brightness_std": "Độ lệch chuẩn",
        "nonzero_ratio": "Tỷ lệ pixel > 0",
    }
    tick_names = [display_labels.get(col, col) for col in corr_df.columns]
    values = corr_df.to_numpy(dtype=np.float64)

    fig, ax = plt.subplots(figsize=(6.2, 5.2))
    im = ax.imshow(values, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Hệ số tương quan Pearson (r)", fontsize=9)

    ax.set_xticks(np.arange(len(tick_names)))
    ax.set_yticks(np.arange(len(tick_names)))
    ax.set_xticklabels(tick_names, rotation=20, ha="right", fontsize=9)
    ax.set_yticklabels(tick_names, fontsize=9)
    ax.set_xlabel("Đặc trưng ảnh", fontsize=10)
    ax.set_ylabel("Đặc trưng ảnh", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            text_color = "white" if abs(values[i, j]) > 0.6 else "black"
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color=text_color, fontsize=10, fontweight="bold")

    fig.tight_layout()
    return fig


def plot_class_pixel_stats_grid(
    mean_images: dict[int, NDArray[np.float64]],
    std_images: dict[int, NDArray[np.float64]],
    class_names: dict[int, str] | None = None,
    title: str = "Ảnh trung bình (hàng trên) và ảnh độ lệch chuẩn pixel (hàng dưới) theo lớp",
) -> Figure:
    """Plot 28x28 class mean images and pixelwise std images side-by-side in two rows."""
    names = CLASS_NAMES if class_names is None else class_names
    labels = sorted(mean_images.keys())
    n_cols = len(labels)

    fig, axes = plt.subplots(2, n_cols, figsize=(1.9 * n_cols, 4.6))
    if n_cols == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    mean_vmax = max(float(img.max()) for img in mean_images.values()) if labels else 1.0
    std_vmax = max(float(img.max()) for img in std_images.values()) if labels else 1.0

    im_mean = None
    im_std = None
    for idx, label in enumerate(labels):
        ax_m = axes[0, idx]
        ax_s = axes[1, idx]
        im_mean = ax_m.imshow(mean_images[label], cmap="gray", vmin=0.0, vmax=mean_vmax)
        im_std = ax_s.imshow(std_images[label], cmap="magma", vmin=0.0, vmax=std_vmax)
        ax_m.set_title(f"{label}: {names.get(label, f'Class {label}')}", fontsize=8.5, fontweight="bold")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        ax_s.set_xticks([])
        ax_s.set_yticks([])

    axes[0, 0].set_ylabel("Ảnh trung bình\n(28×28 px)", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Độ lệch chuẩn\n(28×28 px)", fontsize=9, fontweight="bold")

    unit_suffix = "[0, 1]" if mean_vmax <= 1.0 + 1e-6 else "(0–255)"
    if im_mean is not None:
        cbar_m = fig.colorbar(im_mean, ax=axes[0, :].tolist(), fraction=0.015, pad=0.01)
        cbar_m.set_label(f"Trung bình {unit_suffix}", fontsize=8)
    if im_std is not None:
        cbar_s = fig.colorbar(im_std, ax=axes[1, :].tolist(), fraction=0.015, pad=0.01)
        cbar_s.set_label(f"Độ lệch chuẩn {unit_suffix}", fontsize=8)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.99)
    return fig


def plot_centroid_distance_heatmap(
    distance_df: pd.DataFrame,
    title: str = "Khoảng cách Euclid giữa ảnh trung bình của 10 lớp",
) -> Figure:
    """Plot an annotated heatmap of pairwise Euclidean distances between class centroids."""
    values = distance_df.to_numpy(dtype=np.float64)
    names = distance_df.index.tolist()

    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(values, cmap="viridis_r")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Khoảng cách Euclid (đơn vị chuẩn hóa [0, 1])", fontsize=9)

    ax.set_xticks(np.arange(len(names)))
    ax.set_yticks(np.arange(len(names)))
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Lớp trang phục", fontsize=10)
    ax.set_ylabel("Lớp trang phục", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")

    threshold = values.max() * 0.5 if values.size else 0.0
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            text_color = "white" if values[i, j] < threshold else "black"
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color=text_color, fontsize=7.5)

    fig.tight_layout()
    return fig


def plot_transforms_grid(
    original_image: NDArray[np.uint8] | NDArray[np.floating],
    transformed_images: dict[str, NDArray[np.float64]],
    title: str = "So sánh ảnh gốc và sáu phép biến đổi bằng NumPy",
) -> Figure:
    """Plot the original image alongside all six NumPy-transformed outputs."""
    panels: list[tuple[str, NDArray[np.floating], tuple[float, float]]] = [
        ("Ảnh gốc (0–255)", np.asarray(original_image, dtype=np.float64), (0.0, 255.0)),
        *[
            (name, np.asarray(img, dtype=np.float64), (0.0, 1.0))
            for name, img in transformed_images.items()
        ],
    ]
    n_panels = len(panels)
    n_cols = 4
    n_rows = int(np.ceil(n_panels / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.4 * n_cols, 3.6 * n_rows))
    axes_flat = np.atleast_1d(axes).ravel()

    last_norm_im = None
    for idx, (panel_title, img, (vmin, vmax)) in enumerate(panels):
        ax = axes_flat[idx]
        im = ax.imshow(img, cmap="gray", vmin=vmin, vmax=vmax)
        if idx > 0:
            last_norm_im = im
        ax.set_title(f"{panel_title}\n({img.shape[0]}×{img.shape[1]} px)", fontsize=9.5, fontweight="bold")
        ax.set_xlabel("Cột pixel (px)", fontsize=8)
        ax.set_ylabel("Hàng pixel (px)", fontsize=8)
        ax.tick_params(labelsize=7.5)

    for idx in range(n_panels, len(axes_flat)):
        axes_flat[idx].axis("off")

    if last_norm_im is not None:
        cbar = fig.colorbar(last_norm_im, ax=axes_flat.tolist(), shrink=0.82, pad=0.02)
        cbar.set_label("Cường độ pixel chuẩn hóa [0, 1]", fontsize=9)

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.99)
    return fig


__all__ = [
    "plot_centroid_distance_heatmap",
    "plot_class_pixel_stats_grid",
    "plot_correlation_heatmap",
    "plot_feature_boxplots",
    "plot_label_distribution",
    "plot_pixel_histogram",
    "plot_sample_grid",
    "plot_transforms_grid",
]
