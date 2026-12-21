"""Read and analyze Fashion-MNIST data."""

from .analyzer import CLASS_NAMES, EXPECTED_LABELS, ImageAnalyzer
from .data_loader import IDXFormatError, IDXReader
from .dataset import ImageDataset
from .pca import PCAModel
from .transforms import (
    add_gaussian_noise,
    apply_all_transforms,
    blur_image,
    convolve2d_numpy,
    crop_image,
    flip_horizontal,
    gaussian_kernel,
    normalize_image,
    rotate_90,
    transform_insights,
)
from .visualizer import (
    plot_centroid_distance_heatmap,
    plot_class_pixel_stats_grid,
    plot_correlation_heatmap,
    plot_feature_boxplots,
    plot_label_distribution,
    plot_pca_reconstructions,
    plot_pca_scatter,
    plot_pca_variance,
    plot_pixel_histogram,
    plot_sample_grid,
    plot_transforms_grid,
)

__all__ = [
    "CLASS_NAMES",
    "EXPECTED_LABELS",
    "IDXFormatError",
    "IDXReader",
    "ImageAnalyzer",
    "ImageDataset",
    "PCAModel",
    "add_gaussian_noise",
    "apply_all_transforms",
    "blur_image",
    "convolve2d_numpy",
    "crop_image",
    "flip_horizontal",
    "gaussian_kernel",
    "normalize_image",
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
    "rotate_90",
    "transform_insights",
]
