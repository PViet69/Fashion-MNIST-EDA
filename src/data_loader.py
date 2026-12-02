"""Read and validate gzip-compressed Fashion-MNIST IDX files"""

import gzip
import logging
import struct
import zlib
from math import prod
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .dataset import ImageDataset

_DATA_DIR = Path(__file__).resolve().parents[1] / "data"
_IMAGE_MAGIC = 2051
_LABEL_MAGIC = 2049
_IMAGE_SHAPE = (28, 28)
_MAX_LABEL = 9
_LOGGER = logging.getLogger(__name__)


class IDXFormatError(ValueError):
    """A Fashion-MNIST input file could not be read or failed validation."""


class IDXReader:
    """Load Fashion-MNIST splits or explicit pairs of IDX files."""

    def load_split(self, split: str, data_dir: str | Path = _DATA_DIR) -> ImageDataset:
        """Load the train or test split from a directory of gzip files."""
        if split not in ("train", "test"):
            raise ValueError(f"Expected split 'train' or 'test', got {split!r}")
        directory = Path(data_dir)
        return self.load(directory / f"{split}-images.gz", directory / f"{split}-labels.gz")

    def load(self, image_path: str | Path, label_path: str | Path) -> ImageDataset:
        """Load and validate an image file and its corresponding label file."""
        image_path = Path(image_path)
        label_path = Path(label_path)
        completed = False
        try:
            images = self._read_idx(image_path, _IMAGE_MAGIC, _IMAGE_SHAPE)
            labels = self._read_idx(label_path, _LABEL_MAGIC, ())
            # () here means the shape of one label, since a label is only a number, there's no extra axis
            if np.any(labels > _MAX_LABEL):
                raise IDXFormatError(f"{label_path}: labels must be in the range 0–{_MAX_LABEL}")
            if len(images) != len(labels):
                raise IDXFormatError(
                    f"{image_path} and {label_path}: image count {len(images)} "
                    f"does not match label count {len(labels)}"
                )
        except FileNotFoundError as exc:
            raise IDXFormatError(f"{exc.filename}: file not found") from exc
        else:
            completed = True
            return ImageDataset(images, labels)
        finally:
            _LOGGER.debug("IDX load completed=%s for %s and %s", completed, image_path, label_path)

    @staticmethod
    def _read_idx(path: Path, expected_magic: int, sample_shape: tuple[int, ...]) -> NDArray[np.uint8]:
        try:
            with gzip.open(path, "rb") as stream:
                raw = stream.read()
        except (gzip.BadGzipFile, EOFError, zlib.error) as exc:
            raise OSError(f"{path}: invalid gzip data ({exc})") from exc

        header = struct.Struct(f">{2 + len(sample_shape)}I")
        if len(raw) < header.size:
            raise IDXFormatError(f"{path}: incomplete IDX header, expected {header.size} bytes")
        magic, count, *dimensions = header.unpack_from(raw)
        if magic != expected_magic:
            raise IDXFormatError(f"{path}: expected magic number {expected_magic}, got {magic}")
        if tuple(dimensions) != sample_shape:
            raise IDXFormatError(f"{path}: expected image dimensions {sample_shape}, got {tuple(dimensions)}")

        expected_size = count * prod(sample_shape)
        actual_size = len(raw) - header.size
        if actual_size != expected_size:
            raise IDXFormatError(
                f"{path}: expected {expected_size} payload bytes, got {actual_size}"
            )
        return np.frombuffer(raw, dtype=np.uint8, offset=header.size).reshape((count, *sample_shape))
