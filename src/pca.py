"""Principal Component Analysis (PCA) implemented via NumPy SVD."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray

from .transforms import normalize_image


class PCAModel:
    """Fit PCA on flattened normalized images using numpy.linalg.svd."""

    def __init__(self) -> None:
        self._mean_vector: NDArray[np.float64] | None = None
        self._components: NDArray[np.float64] | None = None
        self._singular_values: NDArray[np.float64] | None = None
        self._explained_variance: NDArray[np.float64] | None = None
        self._explained_variance_ratio: NDArray[np.float64] | None = None
        self._cumulative_variance_ratio: NDArray[np.float64] | None = None
        self._image_shape: tuple[int, int] | None = None
        self._n_samples_fitted: int = 0

    @property
    def is_fitted(self) -> bool:
        return self._components is not None

    @property
    def mean_vector(self) -> NDArray[np.float64]:
        self._require_fitted()
        assert self._mean_vector is not None
        return self._mean_vector

    @property
    def components(self) -> NDArray[np.float64]:
        self._require_fitted()
        assert self._components is not None
        return self._components

    @property
    def singular_values(self) -> NDArray[np.float64]:
        self._require_fitted()
        assert self._singular_values is not None
        return self._singular_values

    @property
    def explained_variance(self) -> NDArray[np.float64]:
        self._require_fitted()
        assert self._explained_variance is not None
        return self._explained_variance

    @property
    def explained_variance_ratio(self) -> NDArray[np.float64]:
        self._require_fitted()
        assert self._explained_variance_ratio is not None
        return self._explained_variance_ratio

    @property
    def cumulative_variance_ratio(self) -> NDArray[np.float64]:
        self._require_fitted()
        assert self._cumulative_variance_ratio is not None
        return self._cumulative_variance_ratio

    @property
    def image_shape(self) -> tuple[int, int]:
        self._require_fitted()
        assert self._image_shape is not None
        return self._image_shape

    @property
    def n_components_available(self) -> int:
        return int(self.components.shape[0])

    @property
    def n_samples_fitted(self) -> int:
        self._require_fitted()
        return self._n_samples_fitted

    def _require_fitted(self) -> None:
        if not self.is_fitted:
            raise RuntimeError("PCAModel must be fitted before calling this method.")

    def _prepare_matrix(
        self,
        images: NDArray[np.uint8] | NDArray[np.floating],
    ) -> tuple[NDArray[np.float64], tuple[int, int], bool]:
        arr = normalize_image(images)
        single = arr.ndim == 2
        if single:
            arr = arr[None, :, :]
        if arr.ndim != 3:
            raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")
        shape = (int(arr.shape[1]), int(arr.shape[2]))
        flat = arr.reshape(arr.shape[0], shape[0] * shape[1]).astype(np.float64, copy=False)
        return flat, shape, single

    def fit(self, images: NDArray[np.uint8] | NDArray[np.floating]) -> PCAModel:
        """Normalize, flatten, center by train mean, and compute SVD."""
        matrix, shape, _ = self._prepare_matrix(images)
        n_samples = matrix.shape[0]
        if n_samples < 2:
            raise ValueError("PCA requires at least 2 samples to fit.")

        mean_vec = matrix.mean(axis=0)
        centered = matrix - mean_vec
        _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
        return self._store_fit(mean_vec, shape, n_samples, singular_values, vt)

    def fit_batches(
        self,
        batches: Iterable[NDArray[np.uint8] | NDArray[np.floating]],
    ) -> PCAModel:
        """Fit PCA via SVD of the centered scatter matrix accumulated by batch."""
        n_samples = 0
        shape = None
        for images in batches:
            matrix, batch_shape, _ = self._prepare_matrix(images)
            count = len(matrix)
            if not count:
                continue
            if shape is not None and batch_shape != shape:
                raise ValueError(f"Expected image shape {shape}, got {batch_shape}")
            batch_mean = matrix.mean(axis=0)
            centered = matrix - batch_mean
            batch_scatter = centered.T @ centered
            if shape is None:
                shape = batch_shape
                mean_vec = batch_mean
                scatter = batch_scatter
            else:
                # Shift both batches to the combined mean without retaining their rows.
                delta = batch_mean - mean_vec
                total = n_samples + count
                scatter += batch_scatter + (n_samples * count / total) * np.outer(delta, delta)
                mean_vec += delta * (count / total)
            n_samples += count

        if shape is None or n_samples < 2:
            raise ValueError("PCA requires at least 2 samples to fit.")
        _, squared_singular_values, vt = np.linalg.svd(scatter, full_matrices=False)
        # The singular values of X.T @ X are the squared singular values of X.
        limit = min(n_samples, len(squared_singular_values))
        return self._store_fit(
            mean_vec, shape, n_samples, np.sqrt(squared_singular_values[:limit]), vt[:limit]
        )

    def _store_fit(
        self,
        mean_vec: NDArray[np.float64],
        shape: tuple[int, int],
        n_samples: int,
        singular_values: NDArray[np.float64],
        vt: NDArray[np.float64],
    ) -> PCAModel:
        sq_singular = singular_values**2
        total_sq = float(sq_singular.sum())
        explained_variance = sq_singular / float(n_samples - 1)
        if total_sq > 0.0:
            explained_ratio = sq_singular / total_sq
        else:
            explained_ratio = np.zeros_like(sq_singular)

        self._mean_vector = mean_vec
        self._components = vt
        self._singular_values = singular_values
        self._explained_variance = explained_variance
        self._explained_variance_ratio = explained_ratio
        self._cumulative_variance_ratio = np.cumsum(explained_ratio)
        self._image_shape = shape
        self._n_samples_fitted = n_samples
        return self

    def transform(
        self,
        images: NDArray[np.uint8] | NDArray[np.floating],
        n_components: int | None = None,
    ) -> NDArray[np.float64]:
        """Project images onto the top principal components using the train mean."""
        self._require_fitted()
        matrix, shape, _ = self._prepare_matrix(images)
        if shape != self.image_shape:
            raise ValueError(f"Expected image shape {self.image_shape}, got {shape}")

        k = self.n_components_available if n_components is None else n_components
        if k < 1 or k > self.n_components_available:
            raise ValueError(
                f"n_components must be in [1, {self.n_components_available}], got {k}"
            )
        centered = matrix - self.mean_vector
        return centered @ self.components[:k].T

    def inverse_transform(
        self,
        scores: NDArray[np.floating],
        clip: bool = True,
    ) -> NDArray[np.float64]:
        """Reconstruct images from PCA scores back into image space."""
        self._require_fitted()
        arr = np.asarray(scores, dtype=np.float64)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D score matrix, got shape {arr.shape}")
        k = arr.shape[1]
        if k < 1 or k > self.n_components_available:
            raise ValueError(
                f"Score dimension must be in [1, {self.n_components_available}], got {k}"
            )
        reconstructed_flat = arr @ self.components[:k] + self.mean_vector
        if clip:
            reconstructed_flat = np.clip(reconstructed_flat, 0.0, 1.0)
        return reconstructed_flat.reshape((arr.shape[0], *self.image_shape))

    def reconstruct(
        self,
        images: NDArray[np.uint8] | NDArray[np.floating],
        n_components: int,
        clip: bool = True,
    ) -> NDArray[np.float64]:
        """Project images to `n_components` PCs and reconstruct them."""
        _, _, single = self._prepare_matrix(images)
        scores = self.transform(images, n_components=n_components)
        reconstructed = self.inverse_transform(scores, clip=clip)
        return reconstructed[0] if single else reconstructed

    def reconstruct_at_levels(
        self,
        images: NDArray[np.uint8] | NDArray[np.floating],
        k_values: list[int] | tuple[int, ...],
        clip: bool = True,
    ) -> dict[int, NDArray[np.float64]]:
        """Reconstruct images at each component count in `k_values`."""
        return {
            int(k): self.reconstruct(images, n_components=int(k), clip=clip)
            for k in k_values
        }

    def reconstruction_mse(
        self,
        images: NDArray[np.uint8] | NDArray[np.floating],
        n_components: int,
    ) -> float:
        """Compute mean squared reconstruction error on normalized [0, 1] images."""
        norm = normalize_image(images)
        rec = self.reconstruct(norm, n_components=n_components, clip=False)
        return float(np.mean((norm - rec) ** 2))

    def components_for_variance(self, threshold: float) -> int:
        """Return the minimum number of components reaching `threshold` cumulative variance."""
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1]")
        cum = self.cumulative_variance_ratio
        idx = int(np.searchsorted(cum, threshold, side="left"))
        return min(idx + 1, self.n_components_available)

    def sample_projection_2d(
        self,
        images: NDArray[np.uint8] | NDArray[np.floating],
        labels: NDArray[np.uint8] | NDArray[np.integer],
        max_samples: int = 2000,
        seed: int = 42,
    ) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        """Sample up to `max_samples` images reproducibly and project onto PC1–PC2."""
        total = len(images)
        count = min(max_samples, total)
        rng = np.random.default_rng(seed)
        indices = np.sort(rng.choice(total, size=count, replace=False))
        coords = self.transform(images[indices], n_components=2)
        return coords, np.asarray(labels[indices], dtype=np.int64)

    def pca_insights(
        self,
        k_values: list[int] | tuple[int, ...] = (10, 30, 50, 100, 200),
    ) -> dict[str, str]:
        """Generate 1-2 sentence Vietnamese observations for all three PCA figures."""
        pc1 = float(self.explained_variance_ratio[0] * 100.0)
        pc2 = float(self.explained_variance_ratio[1] * 100.0)
        pc12 = pc1 + pc2
        k80 = self.components_for_variance(0.80)
        k90 = self.components_for_variance(0.90)
        k95 = self.components_for_variance(0.95)
        valid_ks = [k for k in k_values if k <= self.n_components_available]
        k_low = valid_ks[0] if valid_ks else 1
        k_high = valid_ks[-1] if valid_ks else self.n_components_available
        var_low = float(self.cumulative_variance_ratio[k_low - 1] * 100.0)
        var_high = float(self.cumulative_variance_ratio[k_high - 1] * 100.0)

        return {
            "pca_variance": (
                f"Chỉ cần {k80} thành phần để giữ 80% phương sai, {k90} thành phần cho 90% và {k95} thành phần cho 95% "
                f"(so với {self.n_components_available} chiều gốc). Điều này cho thấy ảnh Fashion-MNIST nằm trong không gian con có số chiều thực nhỏ hơn nhiều."
            ),
            "pca_scatter": (
                f"Hai thành phần đầu PC1 ({pc1:.1f}%) và PC2 ({pc2:.1f}%) giải thích tổng cộng {pc12:.1f}% phương sai. "
                "Các nhóm giày dép (Sandal, Sneaker, Ankle boot) và quần (Trouser) tách biệt khá rõ, còn nhóm áo (T-shirt/top, Pullover, Coat, Shirt) chồng lấn mạnh."
            ),
            "pca_reconstruction": (
                f"Tại k = {k_low} ({var_low:.1f}% phương sai), ảnh tái tạo chỉ giữ được dáng tổng thể mờ; "
                f"đến k = {k_high} ({var_high:.1f}% phương sai), đường viền và chi tiết kết cấu gần sát ảnh gốc."
            ),
        }


__all__ = ["PCAModel"]
