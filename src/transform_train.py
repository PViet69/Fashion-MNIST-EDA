"""Export the six NumPy transformations of the Fashion-MNIST training split."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data_loader import IDXReader
from .dataset import ImageDataset
from .transforms import (
    add_gaussian_noise,
    blur_image,
    crop_image,
    flip_horizontal,
    normalize_image,
    rotate_90,
)


def export_transforms(
    dataset: ImageDataset,
    output_dir: Path,
    *,
    batch_size: int = 1024,
    noise_seed: int = 42,
) -> None:
    """Write six float32 arrays and one shared label array in source order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if dataset.n_samples == 0 or len(dataset.labels) != dataset.n_samples:
        raise ValueError("Expected a nonempty dataset with one label per image")
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")

    noise_rng = np.random.default_rng(noise_seed)
    transforms = {
        "normalized": normalize_image,
        "flipped": flip_horizontal,
        "rotated": rotate_90,
        "cropped": crop_image,
        "noisy": partial(add_gaussian_noise, seed=noise_rng),
        "blurred": blur_image,
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".transforms-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / "results"
        staging.mkdir()
        np.save(staging / "labels.npy", dataset.labels, allow_pickle=False)

        for name, transform in transforms.items():
            first_batch = transform(dataset.images[:batch_size])
            output = np.lib.format.open_memmap(
                staging / f"{name}.npy",
                mode="w+",
                dtype=np.float32,
                shape=(dataset.n_samples, *first_batch.shape[1:]),
            )
            output[:len(first_batch)] = first_batch
            for start in range(len(first_batch), dataset.n_samples, batch_size):
                stop = min(start + batch_size, dataset.n_samples)
                output[start:stop] = transform(dataset.images[start:stop])
            output.flush()
            del output

        staging.rename(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/transforms/train"))
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--noise-seed", type=int, default=42)
    args = parser.parse_args()

    try:
        train = IDXReader().load_split("train", data_dir=args.data_dir)
        export_transforms(
            train,
            args.output_dir,
            batch_size=args.batch_size,
            noise_seed=args.noise_seed,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Đã xuất {train.n_samples:,} ảnh cho mỗi phép biến đổi vào {args.output_dir}.")


if __name__ == "__main__":
    main()
