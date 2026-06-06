# -*- coding: utf-8 -*-
"""
Abstract base class shared by all speckle filter adapters.

Concrete adapters inherit ``SpeckleFilterBase`` and implement ``_apply``.
The ``apply`` method provides shared validation before calling ``_apply``.

License
-------
MIT License
Copyright (c) 2024 geoint.org
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from grdl_sar_filtering._validation import validate_number_looks, validate_sar_array


class SpeckleFilterBase(ABC):
    """Minimal shared interface for SAR speckle filter adapters.

    Subclasses must implement ``_apply``.  Common parameter validation
    is handled here so individual adapters stay thin.

    Parameters
    ----------
    number_looks:
        Equivalent number of looks (ENL / Wishart shape parameter).
        Must be strictly positive.
    """

    def __init__(self, number_looks: float) -> None:
        validate_number_looks(number_looks)
        self.number_looks = number_looks

    def apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """Validate *image* and run the underlying filter.

        Parameters
        ----------
        image:
            SAR array of shape ``(M, N)`` (intensity) or
            ``(M, N, D, D)`` (covariance field).
        **kwargs:
            Backend-specific overrides forwarded to ``_apply``.

        Returns
        -------
        np.ndarray
            Speckle-filtered array with the same shape and dtype family as
            *image*.
        """
        validate_sar_array(image)
        return self._apply(image, **kwargs)

    @abstractmethod
    def _apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """Backend-specific implementation.  Called after validation."""
        ...
