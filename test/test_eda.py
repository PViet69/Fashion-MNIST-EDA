"""Unit tests for T3: ImageAnalyzer and Overview/EDA Matplotlib figures."""

from __future__ import annotations

import unittest
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.analyzer import CLASS_NAMES, ImageAnalyzer
from src.data_loader import IDXReader
from src.dataset import ImageDataset
from src.visualizer import (
    plot_centroid_distance_heatmap,
    plot_class_pixel_stats_grid,
    plot_correlation_heatmap,
    plot_feature_boxplots,
    plot_label_distribution,
    plot_pixel_histogram,
    plot_sample_grid,
)


class TestImageAnalyzerSynthetic(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(7)
        images = []
        labels = []
        for label in range(10):
            base = np.full((6, 28, 28), fill_value=label * 20, dtype=np.int16)
            noise = rng.integers(0, 15, size=(6, 28, 28), dtype=np.int16)
            cls_imgs = np.clip(base + noise, 0, 255).astype(np.uint8)
            cls_imgs[:, :4, :4] = 0
            images.append(cls_imgs)
            labels.append(np.full(6, label, dtype=np.uint8))
        self.dataset = ImageDataset(
            images=np.concatenate(images, axis=0),
            labels=np.concatenate(labels, axis=0),
        )
        self.analyzer = ImageAnalyzer(self.dataset)

    def test_validation_and_label_counts(self) -> None:
        report = self.analyzer.validate_dataset()
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["n_samples"], 60)
        self.assertEqual(report["image_shape"], (28, 28))
        self.assertEqual(report["missing_labels"], [])
        self.assertEqual(report["unexpected_labels"], [])

        counts = self.analyzer.label_counts()
        self.assertEqual(len(counts), 10)
        self.assertTrue((counts["count"] == 6).all())
        self.assertEqual(counts.loc[0, "class_name"], CLASS_NAMES[0])

    def test_features_missing_summary_correlations_outliers(self) -> None:
        features = self.analyzer.image_features()
        self.assertEqual(len(features), 60)
        self.assertListEqual(
            features.columns.tolist(),
            ["label", "class_name", "mean_brightness", "brightness_std", "nonzero_ratio"],
        )

        missing = self.analyzer.missing_value_report(features)
        self.assertTrue((missing["missing_count"] == 0).all())

        summary = self.analyzer.class_summary(features)
        self.assertEqual(len(summary), 10)
        self.assertEqual(int(summary["sample_count"].sum()), 60)

        corr = self.analyzer.feature_correlations(features)
        self.assertEqual(corr.shape, (3, 3))
        np.testing.assert_allclose(np.diag(corr.to_numpy()), np.ones(3), atol=1e-9)

        outliers = self.analyzer.outlier_summary(features)
        self.assertEqual(len(outliers), 3)
        self.assertEqual(self.dataset.n_samples, 60)

    def test_pixel_stats_distances_and_confusable_pairs(self) -> None:
        means, stds, labels = self.analyzer.class_pixel_stats(normalized=True)
        self.assertEqual(means.shape, (10, 28, 28))
        self.assertEqual(stds.shape, (10, 28, 28))
        self.assertEqual(labels, list(range(10)))

        dist_df = self.analyzer.centroid_distance_matrix(normalized=True)
        self.assertEqual(dist_df.shape, (10, 10))
        np.testing.assert_allclose(np.diag(dist_df.to_numpy()), np.zeros(10), atol=1e-9)
        np.testing.assert_allclose(dist_df.to_numpy(), dist_df.to_numpy().T, atol=1e-9)

        pairs = self.analyzer.confusable_class_pairs(top_n=5, normalized=True)
        self.assertEqual(len(pairs), 5)
        self.assertTrue(pairs["euclidean_distance"].is_monotonic_increasing)

    def test_fixed_seed_sampling_and_eda_figures(self) -> None:
        s1 = self.analyzer.sample_images_per_class(samples_per_class=1, seed=42)
        s2 = self.analyzer.sample_images_per_class(samples_per_class=1, seed=42)
        for label in range(10):
            np.testing.assert_array_equal(s1[label], s2[label])

        features = self.analyzer.image_features()
        figures = [
            plot_sample_grid(s1),
            plot_label_distribution(self.analyzer.label_counts()),
            plot_pixel_histogram(self.dataset.images),
            plot_feature_boxplots(features),
            plot_correlation_heatmap(self.analyzer.feature_correlations(features)),
            plot_class_pixel_stats_grid(
                self.analyzer.class_mean_images(normalized=True),
                self.analyzer.class_std_images(normalized=True),
            ),
            plot_centroid_distance_heatmap(self.analyzer.centroid_distance_matrix(normalized=True)),
        ]
        for fig in figures:
            self.assertIsInstance(fig, Figure)
            plt.close(fig)

        insights = self.analyzer.eda_insights()
        expected_keys = {
            "sample_grid",
            "label_distribution",
            "pixel_histogram",
            "feature_boxplots",
            "correlation_heatmap",
            "class_pixel_stats",
            "centroid_distance",
        }
        self.assertEqual(set(insights.keys()), expected_keys)
        for text in insights.values():
            self.assertTrue(len(text) > 20)


class TestImageAnalyzerRealData(unittest.TestCase):
    def test_real_fashion_mnist_train_eda(self) -> None:
        data_dir = Path(__file__).resolve().parents[1] / "data"
        if not (data_dir / "train-images.gz").exists():
            self.skipTest("Local Fashion-MNIST data directory not present")

        train = IDXReader().load_split("train", data_dir=data_dir)
        analyzer = ImageAnalyzer(train)

        report = analyzer.validate_dataset()
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["n_samples"], 60_000)

        summary = analyzer.class_summary()
        self.assertEqual(len(summary), 10)
        self.assertTrue((summary["sample_count"] == 6000).all())

        pairs = analyzer.confusable_class_pairs(top_n=5, normalized=True)
        self.assertEqual(len(pairs), 5)
        top_pair_names = {pairs.loc[0, "class_a"], pairs.loc[0, "class_b"]}
        self.assertTrue(
            top_pair_names.issubset({"Pullover", "Coat", "Shirt", "T-shirt/top", "Dress"}),
            f"Unexpected closest pair: {top_pair_names}",
        )


if __name__ == "__main__":
    unittest.main()
