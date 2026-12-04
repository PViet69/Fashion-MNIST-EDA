"""Read and analyze Fashion-MNIST data."""

from .analyzer import CLASS_NAMES, ImageAnalyzer
from .data_loader import IDXFormatError, IDXReader
from .dataset import ImageDataset
from .visualizer import (
    plot_correlation_heatmap,
    plot_feature_boxplots,
    plot_label_distribution,
    plot_pixel_histogram,
    plot_sample_grid,
)

__all__ = [
    "CLASS_NAMES",
    "IDXFormatError",
    "IDXReader",
    "ImageAnalyzer",
    "ImageDataset",
    "plot_correlation_heatmap",
    "plot_feature_boxplots",
    "plot_label_distribution",
    "plot_pixel_histogram",
    "plot_sample_grid",
]
