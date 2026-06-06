# -*- coding: utf-8 -*-
"""
NL-SAR speckle filter - GRDL processor adapter.

NL-SAR is a non-local, patch-based SAR speckle filter for single- and
multi-channel (PolSAR / InSAR) data. It requires a compiled C extension
(``nlsartoolbox``) that must be built from the nlsar source tree.

Upstream
--------
https://github.com/charles-deledalle/nlsar (CeCILL license)
See also: ``nlsartoolbox_v09_doc.pdf`` in the upstream repo.

Build instructions (Linux)
--------------------------
::

    cd /path/to/nlsar
    ./configure
    make

    # Add build output to PYTHONPATH
    export PYTHONPATH=/path/to/nlsar/interfaces/python3:$PYTHONPATH

Notes
-----
- Linux only in phase 1. Windows/macOS builds are not tested.
- ``nlsartoolbox`` is not available on PyPI. It must be built from source.
- ``sarnlstats`` allocates a native heap object; the adapter releases it with
  ``sarnlstats_free`` in a ``try/finally`` block to prevent memory leaks.
- Upstream ``sarnlsar`` exposes a second equivalent-looks output. The current
  Python wrapper's ownership handling for that second array is unstable in
  practice, so this adapter intentionally uses only the filtered image output.

License (wrapper)
-----------------
MIT License
Copyright (c) 2024 geoint.org
"""

from __future__ import annotations

import logging
from typing import Annotated

import numpy as np

from grdl.image_processing.base import ImageTransform
from grdl.image_processing.params import Desc, Range
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import ImageModality, ProcessorCategory

from grdl_sar_filtering._validation import validate_number_looks, validate_sar_array
from grdl_sar_filtering.filters._base import SpeckleFilterBase

logger = logging.getLogger(__name__)

_NLSAR_IMPORT_ERROR = (
    "The 'nlsartoolbox' C extension is required by NLSARFilter but is not available.\n"
    "Build it from the nlsar source tree (Linux):\n\n"
    "  cd /path/to/nlsar\n"
    "  ./configure\n"
    "  make\n\n"
    "Then add the build directory to PYTHONPATH:\n"
    "  export PYTHONPATH=/path/to/nlsar/interfaces/python3:$PYTHONPATH\n\n"
    "nlsar is licensed under CeCILL - see https://cecill.info for terms."
)


def _require_nlsar():
    """Import nlsartoolbox or raise a clear error with build instructions."""
    try:
        import nlsartoolbox

        return nlsartoolbox
    except ImportError as exc:
        raise ImportError(_NLSAR_IMPORT_ERROR) from exc


class NLSARFilterBackend(SpeckleFilterBase):
    """Low-level NL-SAR adapter independent of GRDL processor decorators."""

    def __init__(
        self,
        number_looks: float,
        *,
        verbose: int = 1,
        rho: float = 1.0,
        h: float = 1.0,
        hWmin: int = 0,
        hWmax: int = 0,
        hPmin: int = 0,
        hPmax: int = 0,
    ) -> None:
        super().__init__(number_looks)
        self.verbose = verbose
        self.rho = rho
        self.h = h
        self.hWmin = hWmin
        self.hWmax = hWmax
        self.hPmin = hPmin
        self.hPmax = hPmax

    def _apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
        """Run NL-SAR and return only the filtered image."""
        nlsartb = _require_nlsar()

        number_looks = float(kwargs.get("number_looks", self.number_looks))
        verbose = int(kwargs.get("verbose", self.verbose))
        rho = float(kwargs.get("rho", self.rho))
        h = float(kwargs.get("h", self.h))
        hWmin = int(kwargs.get("hWmin", self.hWmin))
        hWmax = int(kwargs.get("hWmax", self.hWmax))
        hPmin = int(kwargs.get("hPmin", self.hPmin))
        hPmax = int(kwargs.get("hPmax", self.hPmax))

        image_c = np.ascontiguousarray(image, dtype=np.complex64)

        logger.debug(
            "NL-SAR sarnlstats: shape=%s looks=%.2f verbose=%d",
            image_c.shape,
            number_looks,
            verbose,
        )

        stats_handle = nlsartb.sarnlstats(
            image_c,
            number_looks,
            verbose,
            hWmin,
            hWmax,
            hPmin,
            hPmax,
        )
        try:
            logger.debug("NL-SAR sarnlsar: rho=%.3f h=%.3f", rho, h)
            filtered, _looks = nlsartb.sarnlsar(image_c, stats_handle, verbose, rho, h)
        finally:
            nlsartb.sarnlstats_free(stats_handle)

        return np.asarray(filtered)


@processor_version("1.0.0")
@processor_tags(category=ProcessorCategory.FILTERS, modalities=[ImageModality.SAR])
class NLSARFilter(ImageTransform):
    """NL-SAR multi-channel SAR speckle filter.

    Accepts 4-D covariance fields ``(M, N, D, D)`` or 2-D intensity images
    ``(M, N)`` and preserves input shape.
    """

    number_looks: Annotated[float, Range(min=0.01), Desc("Equivalent number of looks")] = 1.0
    verbose: Annotated[int, Range(min=0, max=3), Desc("C-library verbosity level")] = 1
    rho: Annotated[float, Range(min=0.01), Desc("NL-SAR regularization parameter rho")] = 1.0
    h: Annotated[float, Range(min=0.01), Desc("NL-SAR patch similarity bandwidth h")] = 1.0
    hWmin: Annotated[int, Range(min=0), Desc("Min search-window half-width (0=auto)")] = 0
    hWmax: Annotated[int, Range(min=0), Desc("Max search-window half-width (0=auto)")] = 0
    hPmin: Annotated[int, Range(min=0), Desc("Min patch half-width (0=auto)")] = 0
    hPmax: Annotated[int, Range(min=0), Desc("Max patch half-width (0=auto)")] = 0

    def apply(self, source: np.ndarray, **kwargs) -> np.ndarray:  # type: ignore[override]
        """Apply NL-SAR speckle filtering."""
        validate_sar_array(source)
        params = self._resolve_params(kwargs)
        validate_number_looks(params["number_looks"])

        backend = NLSARFilterBackend(
            number_looks=params["number_looks"],
            verbose=params["verbose"],
            rho=params["rho"],
            h=params["h"],
            hWmin=params["hWmin"],
            hWmax=params["hWmax"],
            hPmin=params["hPmin"],
            hPmax=params["hPmax"],
        )
        return backend._apply(source)
