"""NumPy representation of a Fashion-MNIST data split."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class ImageDataset:
#    Store images and their corresponding labels in sample order

    images: NDArray[np.uint8]
    labels: NDArray[np.uint8]

    @property
    def n_samples(self) -> int:
        return self.images.shape[0]

    @property
    def image_shape(self) -> tuple[int, int]:
        return self.images.shape[1], self.images.shape[2]

    def filter_by_label(self, label: int) -> NDArray[np.uint8]:
        #Return the images with the given label in their original order
        return self.images[self.labels == label]
