"""The threshold neighborhood ``N_K = [K - h, K + h]``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

__all__ = ["Neighborhood"]


@dataclass(frozen=True)
class Neighborhood:
    """Closed neighborhood ``N_K = [K - h, K + h]`` of a threshold ``K``.

    Parameters
    ----------
    threshold : float
        Threshold ``K``.
    half_width : float
        Half width ``h > 0``.
    """

    threshold: float
    half_width: float

    def __post_init__(self) -> None:
        if not np.isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        if not (np.isfinite(self.half_width) and self.half_width > 0):
            raise ValueError("half_width must be a positive finite number")

    @property
    def lower(self) -> float:
        """Lower endpoint ``K - h``."""
        return self.threshold - self.half_width

    @property
    def upper(self) -> float:
        """Upper endpoint ``K + h``."""
        return self.threshold + self.half_width

    @property
    def interval(self) -> tuple[float, float]:
        """``(lower, upper)``."""
        return (self.lower, self.upper)

    def contains(self, y: ArrayLike) -> np.ndarray:
        """Return a boolean mask of ``lower <= y <= upper`` (both ends included).

        Parameters
        ----------
        y : array_like
            Observations.

        Returns
        -------
        numpy.ndarray of bool
        """
        y = np.asarray(y, dtype=float)
        return (y >= self.lower) & (y <= self.upper)
