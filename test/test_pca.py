"""Unit tests for T5: PCA via NumPy SVD and PCA visualizations."""

from __future__ import annotations

import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.data_loader import IDXReader
from src.pca import PCAModel
from src.visualizer import (
    plot_pca_reconstructions,
    plot_pca_scatter,
    plot_pca_variance,
)


class TestPCAModel(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(11)
        # Construct structured low-rank synthetic 28x28 images
        latent = rng.normal(size=(80, 5))
        basis = rng.normal(size=(5, 28 * 28))
        raw = latent @ basis
        raw = (raw - raw.min()) / (raw.max() - raw.min()) * 255.0
        self.train_images = raw[:60].reshape(60, 28, 28).astype(np.uint8)
        self.test_images = raw[60:].reshape(20, 28, 28).astype(np.uint8)
        self.train_labels = np.repeat(np.arange(10, dtype=np.uint8), 6)

    def test_fit_variance_projection_and_reconstruction(self) -> None:
        pca = PCAModel().fit(self.train_images)
        self.assertTrue(pca.is_fitted)
        self.assertEqual(pca.image_shape, (28, 28))
        self.assertAlmostEqual(float(pca.explained_variance_ratio.sum()), 1.0, places=6)
        self.assertTrue(np.all(np.diff(pca.explained_variance_ratio) <= 1e-12))
        self.assertAlmostEqual(float(pca.cumulative_variance_ratio[-1]), 1.0, places=6)

        # Project unseen test images using train mean & components
        scores_test = pca.transform(self.test_images, n_components=5)
        self.assertEqual(scores_test.shape, (20, 5))

        # Reconstruction MSE decreases as k increases
        mse_2 = pca.reconstruction_mse(self.train_images, n_components=2)
        mse_10 = pca.reconstruction_mse(self.train_images, n_components=10)
        self.assertGreater(mse_2, mse_10)

        # Full components reconstruct train images accurately
        full_rec = pca.reconstruct(self.train_images, n_components=pca.n_components_available, clip=False)
        np.testing.assert_allclose(full_rec, self.train_images.astype(np.float64) / 255.0, atol=1e-6)

    def test_pca_figures_and_insights(self) -> None:
        pca = PCAModel().fit(self.train_images)
        coords, sampled_labels = pca.sample_projection_2d(
            self.train_images, self.train_labels, max_samples=40, seed=42
        )
        self.assertEqual(coords.shape, (40, 2))
        self.assertEqual(sampled_labels.shape, (40,))

        k_levels = [2, 5, 10, 20]
        recs = pca.reconstruct_at_levels(self.test_images[:3], k_levels)
        self.assertEqual(sorted(recs.keys()), k_levels)

        figs = [
            plot_pca_variance(pca.explained_variance_ratio, pca.cumulative_variance_ratio),
            plot_pca_scatter(coords, sampled_labels, pca.explained_variance_ratio),
            plot_pca_reconstructions(self.test_images[:3], recs, row_labels=["A", "B", "C"]),
        ]
        for fig in figs:
            self.assertIsInstance(fig, Figure)
            plt.close(fig)

        insights = pca.pca_insights(k_levels)
        self.assertEqual(
            set(insights.keys()),
            {"pca_variance", "pca_scatter", "pca_reconstruction"},
        )

    def test_batched_fit_matches_direct_svd(self) -> None:
        images = self.train_images[:, :6, :7]
        sizes = (13, 24, 23)
        batches = np.split(images, np.cumsum(sizes)[:-1])
        direct = PCAModel().fit(images)
        batched = PCAModel().fit_batches(iter(batches))

        self.assertEqual(batched.n_samples_fitted, len(images))
        np.testing.assert_allclose(batched.mean_vector, direct.mean_vector, atol=1e-14)
        np.testing.assert_allclose(
            batched.explained_variance_ratio, direct.explained_variance_ratio, atol=1e-12
        )
        np.testing.assert_allclose(
            batched.reconstruct(images, n_components=5, clip=False),
            direct.reconstruct(images, n_components=5, clip=False),
            atol=1e-12,
        )

    def test_pca_on_real_fashion_mnist_subset(self) -> None:
        data_dir = Path(__file__).resolve().parents[1] / "data"
        if not (data_dir / "train-images.gz").exists():
            self.skipTest("Local Fashion-MNIST data directory not present")

        train = IDXReader().load_split("train", data_dir=data_dir)
        test = IDXReader().load_split("test", data_dir=data_dir)
        pca = PCAModel().fit(train.images[:5000])
        self.assertEqual(pca.n_components_available, 784)
        self.assertLess(pca.components_for_variance(0.90), 120)
        projected_test = pca.transform(test.images[:100], n_components=50)
        self.assertEqual(projected_test.shape, (100, 50))


if __name__ == "__main__":
    unittest.main()
