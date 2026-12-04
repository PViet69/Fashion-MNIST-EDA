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

__all__ = [
    "plot_label_distribution",
    "plot_sample_grid",
]
