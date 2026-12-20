"""Unit tests for T4: NumPy image transformations and visualization."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

from src.dataset import ImageDataset
from src.transform_train import export_transforms
from src.transforms import (
    add_gaussian_noise,
    apply_all_transforms,
    blur_image,
    convolve2d_numpy,
    crop_image,
    flip_horizontal,
    normalize_image,
    rotate_90,
    transform_insights,
)
from src.visualizer import plot_transforms_grid


class TestImageTransforms(unittest.TestCase):
    def setUp(self) -> None:
        self.image = np.zeros((28, 28), dtype=np.uint8)
        self.image[4:12, 6:10] = 255
        self.image[18:24, 14:22] = 128

    def test_normalize_and_flip_and_rotate(self) -> None:
        norm = normalize_image(self.image)
        self.assertEqual(norm.shape, (28, 28))
        self.assertAlmostEqual(float(norm.min()), 0.0)
        self.assertAlmostEqual(float(norm.max()), 1.0)

        flipped = flip_horizontal(self.image)
        np.testing.assert_allclose(flipped[:, ::-1], norm)

        rot = rotate_90(self.image, k=1)
        np.testing.assert_allclose(rotate_90(rot, k=3), norm)

    def test_crop(self) -> None:
        cropped = crop_image(self.image, margin=4)
        self.assertEqual(cropped.shape, (20, 20))
        np.testing.assert_allclose(cropped, normalize_image(self.image)[4:24, 4:24])
        with self.assertRaises(ValueError):
            crop_image(self.image, margin=14)

    def test_seeded_gaussian_noise_reproducible_and_clipped(self) -> None:
        noisy_a = add_gaussian_noise(self.image, sigma=0.2, seed=123)
        noisy_b = add_gaussian_noise(self.image, sigma=0.2, seed=123)
        noisy_c = add_gaussian_noise(self.image, sigma=0.2, seed=456)
        np.testing.assert_array_equal(noisy_a, noisy_b)
        self.assertFalse(np.allclose(noisy_a, noisy_c))
        self.assertGreaterEqual(float(noisy_a.min()), 0.0)
        self.assertLessEqual(float(noisy_a.max()), 1.0)

    def test_custom_convolution_and_blur(self) -> None:
        identity_kernel = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float64)
        norm = normalize_image(self.image)
        np.testing.assert_allclose(convolve2d_numpy(norm, identity_kernel), norm)

        blurred = blur_image(self.image, kernel_size=3, sigma=1.0)
        self.assertEqual(blurred.shape, (28, 28))
        self.assertGreaterEqual(float(blurred.min()), 0.0)
        self.assertLessEqual(float(blurred.max()), 1.0)
        # Sharp step edge should be smoothed
        self.assertLess(float(blurred.std()), float(norm.std()))

    def test_apply_all_transforms_and_figure(self) -> None:
        results = apply_all_transforms(self.image, crop_margin=4, noise_sigma=0.15, noise_seed=42)
        self.assertEqual(len(results), 6)
        fig = plot_transforms_grid(self.image, results)
        self.assertIsInstance(fig, Figure)
        plt.close(fig)

        commentary = transform_insights("Ankle boot")
        self.assertIn("Ankle boot", commentary)

    def test_export_preserves_image_order_and_seed_across_batches(self) -> None:
        images = np.stack([self.image, self.image.T, self.image, self.image, 255 - self.image])
        labels = np.array([7, 2, 9, 1, 4], dtype=np.uint8)
        dataset = ImageDataset(images, labels)
        expected = {
            "normalized": normalize_image,
            "flipped": flip_horizontal,
            "rotated": rotate_90,
            "cropped": crop_image,
            "noisy": add_gaussian_noise,
            "blurred": blur_image,
        }

        with TemporaryDirectory() as directory:
            first = Path(directory) / "first"
            second = Path(directory) / "second"
            export_transforms(dataset, first, batch_size=2)
            export_transforms(dataset, second, batch_size=4)

            np.testing.assert_array_equal(np.load(first / "labels.npy"), labels)
            self.assertEqual(
                {path.stem for path in first.glob("*.npy")}, {*expected, "labels"}
            )
            for name, transform in expected.items():
                with self.subTest(transform=name):
                    result = np.load(first / f"{name}.npy")
                    self.assertEqual(result.dtype, np.float32)
                    np.testing.assert_array_equal(result, np.load(second / f"{name}.npy"))
                    np.testing.assert_allclose(result, transform(images), atol=1e-7)
            noisy = np.load(first / "noisy.npy")
            self.assertFalse(np.array_equal(noisy[2], noisy[3]))
            with self.assertRaises(FileExistsError):
                export_transforms(dataset, first)
            np.testing.assert_array_equal(np.load(first / "labels.npy"), labels)


if __name__ == "__main__":
    unittest.main()
