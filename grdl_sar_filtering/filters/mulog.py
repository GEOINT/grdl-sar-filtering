# -*- coding: utf-8 -*-
"""
MuLoG speckle filter — GRDL processor adapter.

MuLoG (Multi-Channel Logarithm with Gaussian denoiser) is a variational
PolSAR/InSAR speckle reduction algorithm based on a matrix-log ADMM
formulation with a plug-and-play Gaussian denoiser.

ADMM stands for Alternating Direction Method of Multipliers, an optimization
algorithm that decomposes a difficult objective into simpler subproblems and
iteratively enforces agreement between them via an augmented Lagrangian.

Upstream
--------
https://bitbucket.org/charles_deledalle/mulog2022-python
License: CeCILL (French Copyleft, GPL-compatible)

Install
-------
mulog is an optional dependency; install it separately::

    pip install /path/to/mulog2022-python
    # or, once a PyPI release exists:
    pip install grdl-sar-filtering[mulog]

References
----------
[1] Deledalle et al. (2017). MuLoG, or how to apply Gaussian denoisers to
    multi-channel SAR speckle reduction? IEEE TIP 26(9):4389–4403.
[2] Deledalle et al. (2022). Speckle reduction in matrix-log domain for SAR.
    JMIV 64(3):298–320.

License (wrapper)
-----------------
MIT License
Copyright (c) 2024 geoint.org
"""

from __future__ import annotations

import logging
from typing import Annotated, Any, Optional

import numpy as np

from grdl.image_processing.base import ImageTransform
from grdl.image_processing.params import Desc, Range
from grdl.image_processing.versioning import processor_tags, processor_version
from grdl.vocabulary import ImageModality, ProcessorCategory

from grdl_sar_filtering.filters._base import SpeckleFilterBase
from grdl_sar_filtering._validation import validate_sar_array, validate_number_looks

logger = logging.getLogger(__name__)

_MULOG_IMPORT_ERROR = (
    "The 'mulog' package is required by MulogFilter but is not installed.\n"
    "Install it with:\n"
    "  pip install /path/to/mulog2022-python\n"
    "or install this package with the 'mulog' extra:\n"
    "  pip install grdl-sar-filtering[mulog]\n\n"
    "MuLoG is licensed under CeCILL — see https://cecill.info for terms."
)


def _require_mulog():
    """Import mulog or raise a clear error with install instructions."""
    try:
        import mulog
        return mulog
    except ImportError as exc:
        raise ImportError(_MULOG_IMPORT_ERROR) from exc


# ---------------------------------------------------------------------------
# Low-level adapter (SpeckleFilterBase)
# ---------------------------------------------------------------------------

class MulogFilterBackend(SpeckleFilterBase):
    """Low-level MuLoG adapter; does not depend on GRDL processor decorators.

    Use this if you need the filter in a non-GRDL pipeline.  For GRDL
    runtime/grdk processor discovery, use :class:`MulogFilter` instead.

    Parameters
    ----------
    number_looks:
        Equivalent number of looks (Wishart shape parameter). Must be > 0.
    denoiser_name:
        Name of the built-in Gaussian denoiser to use.  Passed to
        ``mulog.PredefinedGaussianDenoiserNames``; default is ``"bm3d"``.
    admm_iterations:
        Number of ADMM outer iterations (default 6).
    newton_iterations:
        Number of Newton inner iterations per ADMM step (default 10).
    beta:
        ADMM penalty parameter; if ``None`` mulog selects it automatically.
    prescribed_inverse_conditioning:
        Minimum inverse condition number for matrix regularisation (default 1e-4).
    eta:
        PnP-ADMM internal parameter (default 0.95).
    gamma:
        PnP-ADMM internal parameter (default 1.05).
    """

    def __init__(
        self,
        number_looks: float,
        *,
        denoiser_name: str = "bm3d",
        admm_iterations: int = 6,
        newton_iterations: int = 10,
        beta: Optional[float] = None,
        prescribed_inverse_conditioning: float = 1e-4,
        eta: float = 0.95,
        gamma: float = 1.05,
    ) -> None:
        super().__init__(number_looks)
        self.denoiser_name = denoiser_name
        self.admm_iterations = admm_iterations
        self.newton_iterations = newton_iterations
        self.beta = beta
        self.prescribed_inverse_conditioning = prescribed_inverse_conditioning
        self.eta = eta
        self.gamma = gamma

    def _apply(self, image: np.ndarray, **kwargs) -> np.ndarray:
        mulog = _require_mulog()

        # Resolve per-call overrides (keyword arguments shadow instance attrs).
        number_looks = kwargs.get("number_looks", self.number_looks)
        admm_iterations = kwargs.get("admm_iterations", self.admm_iterations)
        newton_iterations = kwargs.get("newton_iterations", self.newton_iterations)
        beta = kwargs.get("beta", self.beta)
        prescribed_inverse_conditioning = kwargs.get(
            "prescribed_inverse_conditioning", self.prescribed_inverse_conditioning
        )
        eta = kwargs.get("eta", self.eta)
        gamma = kwargs.get("gamma", self.gamma)
        denoiser_name = kwargs.get("denoiser_name", self.denoiser_name)

        # Resolve denoiser object from name.
        try:
            denoiser_enum = mulog.PredefinedGaussianDenoiserNames(denoiser_name)
        except ValueError:
            valid = [e.value for e in mulog.PredefinedGaussianDenoiserNames]
            raise ValueError(
                f"Unknown denoiser_name {denoiser_name!r}. "
                f"Valid choices: {valid}."
            )
        denoiser = mulog.PREDEFINED_GAUSSIAN_DENOISER_NAMES_TO_DENOISER[denoiser_enum]

        logger.debug(
            "MuLoG: shape=%s dtype=%s looks=%.2f denoiser=%s admm_iters=%d",
            image.shape, image.dtype, number_looks, denoiser_name, admm_iterations,
        )

        result = mulog.run_mulog(
            image,
            number_looks=number_looks,
            denoiser=denoiser,
            beta=beta,
            admm_iterations=admm_iterations,
            newton_iterations=newton_iterations,
            prescribed_inverse_conditioning=prescribed_inverse_conditioning,
            eta=eta,
            gamma=gamma,
        )

        return np.asarray(result)


# ---------------------------------------------------------------------------
# GRDL processor (discoverable via @processor_tags / entry-point)
# ---------------------------------------------------------------------------

@processor_version('1.0.0')
@processor_tags(category=ProcessorCategory.FILTERS, modalities=[ImageModality.SAR])
class MulogFilter(ImageTransform):
    """MuLoG multi-channel SAR speckle filter.

    Implements the Matrix-Log ADMM algorithm with a plug-and-play Gaussian
    denoiser (MuLoG, Deledalle et al. 2017/2022) for PolSAR / InSAR /
    multi-polarisation SAR covariance fields.

    Accepts 2-D scalar intensity images ``(M, N)`` or 4-D covariance fields
    ``(M, N, D, D)``; preserves the input shape.

    Notes
    -----
    Requires the ``mulog`` package.  Install via::

        pip install grdl-sar-filtering[mulog]

    The MuLoG upstream is licensed under CeCILL — see https://cecill.info.
    """

    number_looks: Annotated[float, Range(min=0.01), Desc("Equivalent number of looks")] = 1.0
    denoiser_name: Annotated[str, Desc("Built-in Gaussian denoiser name")] = "bm3d"
    admm_iterations: Annotated[int, Range(min=1, max=100), Desc("ADMM outer iterations")] = 6
    newton_iterations: Annotated[int, Range(min=1, max=100), Desc("Newton inner iterations")] = 10
    prescribed_inverse_conditioning: Annotated[
        float, Range(min=1e-12, max=1.0), Desc("Minimum inverse condition number")
    ] = 1e-4
    eta: Annotated[float, Range(min=0.0, max=1.0), Desc("PnP-ADMM η parameter")] = 0.95
    gamma: Annotated[float, Range(min=1.0, max=10.0), Desc("PnP-ADMM γ parameter")] = 1.05

    def apply(self, source: np.ndarray, **kwargs) -> np.ndarray:  # type: ignore[override]
        """Apply MuLoG speckle filtering.

        Parameters
        ----------
        source:
            SAR array of shape ``(M, N)`` or ``(M, N, D, D)``.
        **kwargs:
            Override any processor parameter at call time.

        Returns
        -------
        np.ndarray
            Speckle-reduced array with the same shape as *source*.
        """
        validate_sar_array(source)
        params = self._resolve_params(kwargs)
        validate_number_looks(params["number_looks"])

        backend = MulogFilterBackend(
            number_looks=params["number_looks"],
            denoiser_name=params["denoiser_name"],
            admm_iterations=params["admm_iterations"],
            newton_iterations=params["newton_iterations"],
            prescribed_inverse_conditioning=params["prescribed_inverse_conditioning"],
            eta=params["eta"],
            gamma=params["gamma"],
        )
        return backend._apply(source)
