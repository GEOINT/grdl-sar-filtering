# -*- coding: utf-8 -*-
"""
Tests for the MuLoG filter adapter.

Integration tests that actually call mulog are skipped when the 'mulog'
package is not installed (controlled via pytest.importorskip).
"""
import numpy as np
import pytest

from grdl_sar_filtering.filters.mulog import MulogFilter, MulogFilterBackend


class TestMulogFilterBackend:
    """Unit tests that do NOT require mulog to be installed."""

    def test_rejects_bad_number_looks(self):
        with pytest.raises(ValueError):
            MulogFilterBackend(number_looks=-1.0)

    def test_rejects_zero_looks(self):
        with pytest.raises(ValueError):
            MulogFilterBackend(number_looks=0)

    def test_rejects_3d_array(self):
        backend = MulogFilterBackend(number_looks=3.0)
        with pytest.raises(ValueError, match="2-D.*4-D"):
            backend.apply(np.zeros((10, 10, 3)))

    def test_raises_import_error_without_mulog(self, monkeypatch):
        """apply() must raise ImportError with install hint if mulog is absent."""
        import sys
        monkeypatch.setitem(sys.modules, "mulog", None)
        backend = MulogFilterBackend(number_looks=3.0)
        with pytest.raises(ImportError, match="pip install"):
            backend.apply(np.zeros((8, 8)))


class TestMulogFilterIntegration:
    """Integration tests — skipped when mulog is not installed."""

    @pytest.fixture(autouse=True)
    def require_mulog(self):
        pytest.importorskip("mulog", reason="mulog not installed")

    @pytest.fixture
    def scalar_image(self):
        rng = np.random.default_rng(42)
        return rng.exponential(scale=1.0, size=(32, 32)).astype(np.float64)

    @pytest.fixture
    def covariance_image(self):
        """Synthetic 2×2 diagonal covariance field (always positive definite)."""
        rng = np.random.default_rng(42)
        M, N, D = 16, 16, 2
        field = np.zeros((M, N, D, D), dtype=complex)
        for i in range(D):
            field[:, :, i, i] = rng.exponential(scale=1.0, size=(M, N))
        return field

    def test_scalar_shape_preserved(self, scalar_image):
        f = MulogFilter(number_looks=3.0)
        result = f.apply(scalar_image)
        assert result.shape == scalar_image.shape

    def test_covariance_shape_preserved(self, covariance_image):
        f = MulogFilter(number_looks=3.0)
        result = f.apply(covariance_image)
        assert result.shape == covariance_image.shape

    def test_constant_image_approximately_unchanged(self):
        """Flat intensity image should be near-unchanged by speckle filtering."""
        image = np.ones((32, 32), dtype=np.float64)
        f = MulogFilter(number_looks=4.0)
        result = f.apply(image)
        np.testing.assert_allclose(result, image, atol=0.05)

    def test_factory_kwarg_override(self, scalar_image):
        """Per-call kwargs should override instance defaults."""
        f = MulogFilter(number_looks=1.0)
        result = f.apply(scalar_image, number_looks=3.0)
        assert result.shape == scalar_image.shape

    def test_invalid_denoiser_name_raises(self, scalar_image):
        f = MulogFilter(number_looks=3.0, denoiser_name="invalid_denoiser")
        with pytest.raises(ValueError, match="Unknown denoiser_name"):
            f.apply(scalar_image)
