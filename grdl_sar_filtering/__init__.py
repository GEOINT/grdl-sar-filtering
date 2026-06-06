# -*- coding: utf-8 -*-
"""
grdl-sar-filtering
==================

Multi-channel SAR speckle filtering algorithms for the GRDL framework.

Provides GRDL-compatible processor wrappers for:
- **MuLoG** (Multi-Channel Logarithm with Gaussian denoiser) — pure Python,
  install via ``pip install grdl-sar-filtering[mulog]``.
- **NL-SAR** (Non-Local SAR) — requires compiled C extension; see README for
  build instructions.

Quick start
-----------
Class-based (integrates with grdl-runtime / grdk processor discovery):

    >>> from grdl_sar_filtering.filters import MulogFilter
    >>> f = MulogFilter(number_looks=3)
    >>> filtered = f.apply(covariance_image)   # (M, N, D, D) complex array

Factory API (backend-agnostic):

    >>> from grdl_sar_filtering import create_speckle_filter
    >>> f = create_speckle_filter("mulog", number_looks=3)
    >>> filtered = f.apply(covariance_image)

License
-------
MIT License — wrapper code.

MuLoG and NL-SAR upstream packages are licensed under CeCILL and are
optional dependencies. They are not bundled with this package; see README
for details and license texts.

Copyright (c) 2024 geoint.org
"""

from .factory import create_speckle_filter as create_speckle_filter
from .filters import MulogFilter as MulogFilter, NLSARFilter as NLSARFilter

__all__ = [
    "create_speckle_filter",
    "MulogFilter",
    "NLSARFilter",
]
