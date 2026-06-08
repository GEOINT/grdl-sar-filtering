# -*- coding: utf-8 -*-
"""
Tests for the NL-SAR filter adapter.

All tests requiring the compiled nlsartoolbox module are skipped when it is
absent (controlled via pytest.importorskip).
"""
import numpy as np
import pytest

from grdl_sar_filtering.filters.nlsar import NLSARFilter, NLSARFilterBackend


def _make_wishart_noise(m: int = 32, n: int = 32, d: int = 2, looks: int = 3, seed: int = 123):
    """Create a homogeneous complex Wishart covariance field for NL-SAR stats."""
    rng = np.random.default_rng(seed)
    sigma = np.eye(d, dtype=np.complex64)
    chol = np.linalg.cholesky(sigma)
    noise = np.empty((m, n, d, d), dtype=np.complex64)

    for i in range(m):
        for j in range(n):
            samples = (
                rng.normal(size=(looks, d)) + 1j * rng.normal(size=(looks, d))
            ).astype(np.complex64) / np.sqrt(2.0)
            samples = samples @ chol.T
            noise[i, j] = ((samples.conj().T @ samples) / looks).astype(np.complex64)
    return noise


class TestNLSARFilterBackend:
    """Unit tests that do NOT require nlsartoolbox to be compiled."""

    def test_rejects_bad_number_looks(self):
        with pytest.raises(ValueError):
            NLSARFilterBackend(number_looks=-1.0)

    def test_rejects_3d_array(self):
        backend = NLSARFilterBackend(number_looks=3.0)
        with pytest.raises(ValueError, match="2-D.*4-D"):
            backend.apply(np.zeros((10, 10, 3)))

    def test_raises_import_error_without_nlsar(self, monkeypatch):
        """apply() must raise ImportError with build hint if nlsartoolbox is absent."""
        import sys
        monkeypatch.setitem(sys.modules, "nlsartoolbox", None)
        backend = NLSARFilterBackend(number_looks=3.0)
        with pytest.raises(ImportError, match="./configure"):
            backend.apply(
                np.zeros((4, 4, 2, 2), dtype=complex),
                noise_image=np.zeros((4, 4, 2, 2), dtype=complex),
            )

    def test_requires_noise_image(self):
        backend = NLSARFilterBackend(number_looks=3.0)
        with pytest.raises(ValueError, match="noise_image"):
            backend.apply(np.zeros((4, 4, 2, 2), dtype=complex))


class TestNLSARFilterIntegration:
    """Integration tests — skipped when nlsartoolbox is not compiled/installed."""

    @pytest.fixture(autouse=True)
    def require_nlsar(self):
        pytest.importorskip(
            "nlsartoolbox", reason="nlsartoolbox not compiled/installed"
        )

    @pytest.fixture
    def covariance_image(self):
        """Synthetic 2×2 diagonal covariance field."""
        rng = np.random.default_rng(42)
        M, N, D = 32, 32, 2
        field = np.zeros((M, N, D, D), dtype=np.complex64)
        for i in range(D):
            field[:, :, i, i] = rng.exponential(scale=1.0, size=(M, N)).astype(
                np.float32
            )
        return field

    @pytest.fixture
    def noise_image(self):
        return _make_wishart_noise(looks=3)

    def test_covariance_shape_preserved(self, covariance_image, noise_image):
        f = NLSARFilter(number_looks=3.0, verbose=0)
        result = f.apply(covariance_image, noise_image=noise_image)
        assert result.shape == covariance_image.shape

    def test_factory_kwarg_override(self, covariance_image, noise_image):
        f = NLSARFilter(number_looks=1.0, verbose=0)
        result = f.apply(covariance_image, number_looks=3.0, noise_image=noise_image)
        assert result.shape == covariance_image.shape
