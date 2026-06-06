# -*- coding: utf-8 -*-
"""
Tests for the shared validation helpers.
"""
import numpy as np
import pytest

from grdl_sar_filtering._validation import validate_sar_array, validate_number_looks


class TestValidateSarArray:
    def test_accepts_2d(self):
        validate_sar_array(np.zeros((32, 32)))

    def test_accepts_4d_square(self):
        validate_sar_array(np.zeros((32, 32, 3, 3), dtype=complex))

    def test_rejects_3d(self):
        with pytest.raises(ValueError, match="2-D.*4-D"):
            validate_sar_array(np.zeros((32, 32, 3)))

    def test_rejects_4d_nonsquare(self):
        with pytest.raises(ValueError, match="equal last two"):
            validate_sar_array(np.zeros((32, 32, 3, 4)))

    def test_rejects_non_ndarray(self):
        with pytest.raises(TypeError, match="numpy.ndarray"):
            validate_sar_array([[1, 2], [3, 4]])


class TestValidateNumberLooks:
    def test_accepts_positive_int(self):
        validate_number_looks(3)

    def test_accepts_positive_float(self):
        validate_number_looks(1.5)

    def test_rejects_zero(self):
        with pytest.raises(ValueError, match="strictly positive"):
            validate_number_looks(0)

    def test_rejects_negative(self):
        with pytest.raises(ValueError, match="strictly positive"):
            validate_number_looks(-1.0)

    def test_rejects_string(self):
        with pytest.raises(TypeError, match="numeric"):
            validate_number_looks("3")
