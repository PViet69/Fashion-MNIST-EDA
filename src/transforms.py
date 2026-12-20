"""NumPy image transformation primitives for Fashion-MNIST."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def normalize_image(image: NDArray[np.uint8] | NDArray[np.floating]) -> NDArray[np.float64]:
    """Normalize pixel intensities to [0.0, 1.0]."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if arr.max() > 1.0 or np.issubdtype(np.asarray(image).dtype, np.integer):
        arr = arr / 255.0
    return np.clip(arr, 0.0, 1.0)


def flip_horizontal(image: NDArray[np.uint8] | NDArray[np.floating]) -> NDArray[np.float64]:
    """Flip an image (or batch of images) horizontally using NumPy slicing."""
    arr = normalize_image(image)
    return arr[..., ::-1].copy()


def rotate_90(
    image: NDArray[np.uint8] | NDArray[np.floating],
    k: int = 1,
) -> NDArray[np.float64]:
    """Rotate a 2D image (or batch of images) by k * 90 degrees counter-clockwise."""
    arr = normalize_image(image)
    axes = (-2, -1)
    return np.rot90(arr, k=k, axes=axes).copy()


def crop_image(
    image: NDArray[np.uint8] | NDArray[np.floating],
    margin: int = 4,
) -> NDArray[np.float64]:
    """Center-crop an image by removing `margin` pixels from each border."""
    arr = normalize_image(image)
    height, width = arr.shape[-2], arr.shape[-1]
    if margin < 0 or 2 * margin >= min(height, width):
        raise ValueError(
            f"Invalid crop margin {margin} for image shape {(height, width)}"
        )
    if margin == 0:
        return arr.copy()
    return arr[..., margin : height - margin, margin : width - margin].copy()


def add_gaussian_noise(
    image: NDArray[np.uint8] | NDArray[np.floating],
    sigma: float = 0.15,
    seed: int | np.random.Generator = 42,
) -> NDArray[np.float64]:
    """Add Gaussian noise using a seed or a generator shared across batches."""
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    arr = normalize_image(image)
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=sigma, size=arr.shape)
    return np.clip(arr + noise, 0.0, 1.0)


def gaussian_kernel(size: int = 3, sigma: float = 1.0) -> NDArray[np.float64]:
    """Construct a normalized 2D Gaussian blur kernel."""
    if size < 1 or size % 2 == 0:
        raise ValueError("Kernel size must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be positive")
    radius = size // 2
    coords = np.arange(-radius, radius + 1, dtype=np.float64)
    yy, xx = np.meshgrid(coords, coords, indexing="ij")
    kernel = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    return kernel / kernel.sum()


def convolve2d_numpy(
    image: NDArray[np.floating],
    kernel: NDArray[np.floating],
    pad_mode: str = "edge",
) -> NDArray[np.float64]:
    """Apply spatial convolution to one image or a batch using NumPy."""
    arr = np.asarray(image, dtype=np.float64)
    ker = np.asarray(kernel, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected a 2D image or a batch of images, got shape {arr.shape}")
    if ker.ndim != 2 or ker.shape[0] % 2 == 0 or ker.shape[1] % 2 == 0:
        raise ValueError(f"Expected an odd-sized 2D kernel, got shape {ker.shape}")

    kh, kw = ker.shape
    pad_h, pad_w = kh // 2, kw // 2
    # Flip kernel for true mathematical convolution (symmetric kernels are identical)
    flipped_kernel = ker[::-1, ::-1]
    padding = ((0, 0),) * (arr.ndim - 2) + ((pad_h, pad_h), (pad_w, pad_w))
    padded = np.pad(arr, padding, mode=pad_mode)
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(-2, -1))
    return np.einsum("...ij,ij->...", windows, flipped_kernel)


def blur_image(
    image: NDArray[np.uint8] | NDArray[np.floating],
    kernel_size: int = 3,
    sigma: float = 1.0,
) -> NDArray[np.float64]:
    """Blur an image or a batch with a custom NumPy Gaussian convolution."""
    arr = normalize_image(image)
    kernel = gaussian_kernel(size=kernel_size, sigma=sigma)
    blurred = convolve2d_numpy(arr, kernel, pad_mode="edge")
    return np.clip(blurred, 0.0, 1.0)


def apply_all_transforms(
    image: NDArray[np.uint8] | NDArray[np.floating],
    crop_margin: int = 4,
    noise_sigma: float = 0.15,
    noise_seed: int = 42,
    blur_kernel_size: int = 3,
    blur_sigma: float = 1.0,
) -> dict[str, NDArray[np.float64]]:
    """Apply all six required NumPy image transformations to a single sample image."""
    return {
        "Chuẩn hóa [0, 1]": normalize_image(image),
        "Lật ngang": flip_horizontal(image),
        "Xoay 90°": rotate_90(image, k=1),
        f"Cắt viền ({crop_margin} px)": crop_image(image, margin=crop_margin),
        f"Thêm nhiễu (σ={noise_sigma:.2f}, seed={noise_seed})": add_gaussian_noise(
            image, sigma=noise_sigma, seed=noise_seed
        ),
        f"Làm mờ tích chập ({blur_kernel_size}×{blur_kernel_size})": blur_image(
            image, kernel_size=blur_kernel_size, sigma=blur_sigma
        ),
    }


def transform_insights(
    class_name: str,
    crop_margin: int = 4,
    noise_sigma: float = 0.15,
    noise_seed: int = 42,
    blur_kernel_size: int = 3,
) -> str:
    """Return a concise 1-2 sentence commentary for the six-transform showcase."""
    return (
        f"Trên ảnh mẫu lớp {class_name}, chuẩn hóa đưa thang cường độ về [0, 1], lật ngang giữ nguyên ngữ nghĩa trang phục "
        f"còn xoay 90° và cắt {crop_margin} px ở mỗi cạnh làm thay đổi định hướng hoặc loại bỏ phần nền đen. "
        f"Nhiễu Gaussian (σ = {noise_sigma:.2f}, seed = {noise_seed}) tạo độ hạt có thể tái lập trong [0, 1], "
        f"trong khi tích chập làm mờ {blur_kernel_size}×{blur_kernel_size} làm dịu biên cạnh chi tiết."
    )


__all__ = [
    "add_gaussian_noise",
    "apply_all_transforms",
    "blur_image",
    "convolve2d_numpy",
    "crop_image",
    "flip_horizontal",
    "gaussian_kernel",
    "normalize_image",
    "rotate_90",
    "transform_insights",
]
