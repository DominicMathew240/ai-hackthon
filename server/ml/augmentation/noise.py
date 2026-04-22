"""
Gaussian noise augmenter for numeric feature matrices.

This augmenter adds small Gaussian noise to each feature column based on
column-wise standard deviation. It's intentionally simple and deterministic
via an optional seed for reproducibility.
"""
from typing import Tuple

import numpy as np


class GaussianNoiseAugmenter:
    def __init__(self, noise_scale: float = 0.05, seed: int | None = None):
        self.noise_scale = float(noise_scale)
        self.seed = None if seed is None else int(seed)
        if self.seed is not None:
            np.random.seed(self.seed)

    def augment(self, X: np.ndarray, y: np.ndarray, n_copies: int = 1) -> Tuple[np.ndarray, np.ndarray]:
        """Return augmented (X, y) arrays.

        X: ndarray shape (n_samples, n_features)
        y: ndarray shape (n_samples,)
        n_copies: number of augmented copies to generate per original sample
        """
        X = np.asarray(X)
        y = np.asarray(y)
        if n_copies <= 0:
            return X, y

        # Column-wise scale (avoid zero by floor)
        col_std = X.std(axis=0)
        col_std[col_std == 0] = 1.0
        sigma = col_std * float(self.noise_scale)

        new_X = [X]
        new_y = [y]
        for _ in range(n_copies):
            noise = np.random.normal(loc=0.0, scale=sigma, size=X.shape)
            aug = X + noise
            new_X.append(aug)
            new_y.append(y.copy())

        X_aug = np.vstack(new_X)
        y_aug = np.concatenate(new_y)
        return X_aug, y_aug
