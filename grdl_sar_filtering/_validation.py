# -*- coding: utf-8 -*-
"""
Shared validation and input-normalization helpers for SAR speckle filters.

All filter adapters in this package operate on NumPy arrays.  SAR data comes
in two shapes:

- **Scalar/intensity**: ``(M, N)`` — single-channel intensity image.
- **Covariance field**: ``(M, N, D, D)`` — field of D×D Hermitian
  positive-definite covariance matrices (PolSAR, InSAR, DualPol, …).

This module provides lightweight validation to gate inputs before passing
them to an upstream library, and provides common ``number_looks`` bounds
checking shared by all adapters.

License
-------
MIT License
Copyright (c) 2024 geoint.org
"""

from __future__ import annotations

import numpy as np


# ---------------------------------------------------------------------------
# Array shape constants
# ---------------------------------------------------------------------------

_VALID_NDIMS = (2, 4)


def validate_sar_array(arr: np.ndarray, name: str = "image") -> None:
    """Raise ``ValueError`` if *arr* is not a valid SAR filter input.

    Valid shapes are:
    - ``(M, N)`` — scalar intensity
    - ``(M, N, D, D)`` — covariance field where the last two dims are equal

    Parameters
    ----------
    arr:
        The array to validate.
    name:
        Variable name to include in error messages.
    """
    if not isinstance(arr, np.ndarray):
        raise TypeError(
            f"'{name}' must be a numpy.ndarray, got {type(arr).__name__!r}."
        )
    if arr.ndim not in _VALID_NDIMS:
        raise ValueError(
            f"'{name}' must be 2-D (M, N) or 4-D (M, N, D, D); "
            f"got shape {arr.shape}."
        )
    if arr.ndim == 4 and arr.shape[2] != arr.shape[3]:
        raise ValueError(
            f"'{name}' covariance field must have equal last two dimensions; "
            f"got shape {arr.shape}."
        )


def validate_number_looks(number_looks: float, name: str = "number_looks") -> None:
    """Raise ``ValueError`` if *number_looks* is not strictly positive.

    Parameters
    ----------
    number_looks:
        Equivalent number of looks (ENL / Wishart shape parameter).
    name:
        Variable name to include in error messages.
    """
    if not isinstance(number_looks, (int, float)):
        raise TypeError(
            f"'{name}' must be a numeric type, got {type(number_looks).__name__!r}."
        )
    if number_looks <= 0:
        raise ValueError(f"'{name}' must be strictly positive; got {number_looks!r}.")
