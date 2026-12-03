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


def plot_pca_variance(
    explained_ratio: NDArray[np.float64],
    cumulative_ratio: NDArray[np.float64],
    max_components: int | None = None,
    title: str = "Tỷ lệ phương sai giải thích riêng lẻ và tích lũy theo số thành phần PCA",
) -> Figure:
    """Plot individual and cumulative explained variance ratio curves."""
    limit = len(explained_ratio) if max_components is None else min(max_components, len(explained_ratio))
    xs = np.arange(1, limit + 1)
    ind_pct = explained_ratio[:limit] * 100.0
    cum_pct = cumulative_ratio[:limit] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    top_ind = min(50, limit)
    ax1.plot(xs[:top_ind], ind_pct[:top_ind], marker="o", markersize=3, color="#1F77B4", label="Phương sai từng thành phần")
    ax1.set_xlabel("Thành phần chính (PC)", fontsize=10)
    ax1.set_ylabel("Phương sai giải thích (%)", fontsize=10)
    ax1.set_title(f"Phương sai riêng ({top_ind} thành phần đầu)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right")

    ax2.plot(xs, cum_pct, color="#D95F02", linewidth=2.0, label="Phương sai tích lũy (%)")
    for thresh, color in [(80.0, "#2CA02C"), (90.0, "#9467BD"), (95.0, "#E377C2")]:
        ax2.axhline(thresh, linestyle="--", linewidth=1.0, color=color, alpha=0.8, label=f"Mốc {int(thresh)}%")
    ax2.set_xlabel("Số lượng thành phần chính (k)", fontsize=10)
    ax2.set_ylabel("Phương sai tích lũy (%)", fontsize=10)
    ax2.set_ylim(0, 102)
    ax2.set_title("Phương sai tích lũy", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    return fig


def plot_pca_scatter(
    coords_2d: NDArray[np.float64],
    labels: NDArray[np.integer],
    explained_ratio: NDArray[np.float64],
    class_names: dict[int, str] | None = None,
    title: str = "Biểu đồ phân tán PC1–PC2 theo nhãn trang phục",
) -> Figure:
    """Plot a 2D scatter plot of PC1 vs PC2 colored by class label."""
    names = CLASS_NAMES if class_names is None else class_names
    fig, ax = plt.subplots(figsize=(9.5, 6.4))
    cmap = plt.get_cmap("tab10")
    unique_labels = sorted({int(v) for v in np.unique(labels)})

    for idx, label in enumerate(unique_labels):
        mask = labels == label
        ax.scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            s=14,
            alpha=0.65,
            color=cmap(idx % 10),
            label=f"{label}: {names.get(label, f'Class {label}')}",
        )

    pc1_pct = float(explained_ratio[0] * 100.0)
    pc2_pct = float(explained_ratio[1] * 100.0) if len(explained_ratio) > 1 else 0.0
    ax.set_xlabel(f"PC1 ({pc1_pct:.1f}% phương sai)", fontsize=10)
    ax.set_ylabel(f"PC2 ({pc2_pct:.1f}% phương sai)", fontsize=10)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(title="Lớp trang phục", bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8.5, markerscale=1.4)
    fig.tight_layout()
    return fig


def plot_pca_reconstructions(
    original_images: NDArray[np.floating] | NDArray[np.uint8],
    reconstructions_by_k: dict[int, NDArray[np.float64]],
    row_labels: list[str] | None = None,
    title: str = "So sánh ảnh gốc và ảnh tái tạo PCA theo các mức k",
) -> Figure:
    """Plot original images alongside PCA reconstructions for multiple values of k."""
    orig = np.asarray(original_images, dtype=np.float64)
    if orig.ndim == 2:
        orig = orig[None, :, :]
    if orig.max() > 1.0:
        orig = orig / 255.0

    k_list = sorted(reconstructions_by_k.keys())
    n_rows = orig.shape[0]
    n_cols = 1 + len(k_list)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.1 * n_cols, 2.2 * n_rows))
    if n_rows == 1:
        axes = np.atleast_2d(axes)

    im = None
    for row_idx in range(n_rows):
        ax0 = axes[row_idx, 0]
        im = ax0.imshow(orig[row_idx], cmap="gray", vmin=0.0, vmax=1.0)
        if row_idx == 0:
            ax0.set_title("Ảnh gốc", fontsize=9.5, fontweight="bold")
        if row_labels is not None and row_idx < len(row_labels):
            ax0.set_ylabel(row_labels[row_idx], fontsize=8.5, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        for col_idx, k in enumerate(k_list, start=1):
            rec_batch = reconstructions_by_k[k]
            rec_img = rec_batch[row_idx] if rec_batch.ndim == 3 else rec_batch
            ax = axes[row_idx, col_idx]
            im = ax.imshow(rec_img, cmap="gray", vmin=0.0, vmax=1.0)
            if row_idx == 0:
                ax.set_title(f"k = {k}", fontsize=9.5, fontweight="bold")
            ax.set_xticks([])
            ax.set_yticks([])

    if im is not None:
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
        cbar.set_label("Cường độ pixel chuẩn hóa [0, 1]", fontsize=8.5)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=0.995)
    return fig


__all__ = [
    "plot_centroid_distance_heatmap",
    "plot_class_pixel_stats_grid",
    "plot_correlation_heatmap",
    "plot_feature_boxplots",
    "plot_label_distribution",
    "plot_pca_reconstructions",
    "plot_pca_scatter",
    "plot_pca_variance",
    "plot_pixel_histogram",
    "plot_sample_grid",
    "plot_transforms_grid",
]
