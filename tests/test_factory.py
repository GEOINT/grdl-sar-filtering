# -*- coding: utf-8 -*-
"""
Tests for the factory module.
"""
import pytest

from grdl_sar_filtering.factory import create_speckle_filter
from grdl_sar_filtering.filters.mulog import MulogFilter
from grdl_sar_filtering.filters.nlsar import NLSARFilter


class TestCreateSpeckleFilter:
    def test_raises_on_unknown_backend(self):
        with pytest.raises(ValueError, match="Unknown speckle filter backend"):
            create_speckle_filter("unknown_backend")

    def test_error_includes_available_backends(self):
        with pytest.raises(ValueError, match="mulog"):
            create_speckle_filter("invalid")

    def test_mulog_returns_correct_type(self):
        mulog = pytest.importorskip("mulog", reason="mulog not installed")  # noqa: F841
        f = create_speckle_filter("mulog", number_looks=3.0)
        assert isinstance(f, MulogFilter)

    def test_nlsar_returns_correct_type(self):
        nlsartoolbox = pytest.importorskip(
            "nlsartoolbox", reason="nlsartoolbox not compiled/installed"
        )  # noqa: F841
        f = create_speckle_filter("nlsar", number_looks=3.0)
        assert isinstance(f, NLSARFilter)
