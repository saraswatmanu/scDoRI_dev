"""
Tests for numerical stability functions (safe division, normalization, etc.).
"""

import numpy as np
import pytest
import torch

from scdori._core.constants import EPSILON_DIVISION, EPSILON_NORMALIZE, NUMPY_DTYPE
from scdori._core.utils import (
    check_for_nan_inf,
    ensure_torch_dtype,
    safe_divide_numpy,
    safe_divide_torch,
    safe_normalize_rows_numpy,
)


class TestSafeDivideTorch:
    """Tests for safe_divide_torch function."""

    def test_normal_division(self):
        """Test safe division with normal values."""
        numerator = torch.tensor([4.0, 6.0, 8.0])
        denominator = torch.tensor([2.0, 3.0, 4.0])
        result = safe_divide_torch(numerator, denominator)
        expected = torch.tensor([2.0, 2.0, 2.0])
        assert torch.allclose(result, expected)

    def test_division_by_zero(self):
        """Test safe division when denominator contains zeros."""
        numerator = torch.tensor([4.0, 6.0, 8.0])
        denominator = torch.tensor([2.0, 0.0, 4.0])
        result = safe_divide_torch(numerator, denominator, fill_value=0.0)
        expected = torch.tensor([2.0, 0.0, 2.0])
        assert torch.allclose(result, expected)

    def test_division_by_very_small(self):
        """Test safe division when denominator is very small."""
        numerator = torch.tensor([4.0, 6.0, 8.0])
        denominator = torch.tensor([2.0, 1e-12, 4.0])
        result = safe_divide_torch(numerator, denominator, eps=1e-9, fill_value=0.0)
        # Second element should be filled with 0.0 since denominator < eps
        assert torch.abs(result[0] - 2.0) < 1e-6
        assert torch.abs(result[1] - 0.0) < 1e-6
        assert torch.abs(result[2] - 2.0) < 1e-6

    def test_custom_fill_value(self):
        """Test safe division with custom fill value."""
        numerator = torch.tensor([4.0, 6.0, 8.0])
        denominator = torch.tensor([2.0, 0.0, 4.0])
        result = safe_divide_torch(numerator, denominator, fill_value=99.0)
        expected = torch.tensor([2.0, 99.0, 2.0])
        assert torch.allclose(result, expected)

    def test_batch_division(self):
        """Test safe division with batch (2D) tensors."""
        numerator = torch.tensor([[4.0, 6.0], [8.0, 10.0]])
        denominator = torch.tensor([[2.0, 0.0], [4.0, 5.0]])
        result = safe_divide_torch(numerator, denominator, fill_value=0.0)
        expected = torch.tensor([[2.0, 0.0], [2.0, 2.0]])
        assert torch.allclose(result, expected)


class TestSafeDivideNumpy:
    """Tests for safe_divide_numpy function."""

    def test_normal_division(self):
        """Test safe division with normal values."""
        numerator = np.array([4.0, 6.0, 8.0])
        denominator = np.array([2.0, 3.0, 4.0])
        result = safe_divide_numpy(numerator, denominator)
        expected = np.array([2.0, 2.0, 2.0], dtype=NUMPY_DTYPE)
        assert np.allclose(result, expected)
        assert result.dtype == np.float32

    def test_division_by_zero(self):
        """Test safe division when denominator contains zeros."""
        numerator = np.array([4.0, 6.0, 8.0])
        denominator = np.array([2.0, 0.0, 4.0])
        result = safe_divide_numpy(numerator, denominator, fill_value=0.0)
        expected = np.array([2.0, 0.0, 2.0], dtype=NUMPY_DTYPE)
        assert np.allclose(result, expected)

    def test_dtype_preservation(self):
        """Test that output is always float32."""
        numerator = np.array([4.0, 6.0, 8.0], dtype=np.float64)
        denominator = np.array([2.0, 3.0, 4.0], dtype=np.float64)
        result = safe_divide_numpy(numerator, denominator)
        assert result.dtype == np.float32

    def test_custom_fill_value(self):
        """Test safe division with custom fill value."""
        numerator = np.array([4.0, 6.0, 8.0])
        denominator = np.array([2.0, 0.0, 4.0])
        result = safe_divide_numpy(numerator, denominator, fill_value=-1.0)
        expected = np.array([2.0, -1.0, 2.0], dtype=NUMPY_DTYPE)
        assert np.allclose(result, expected)


class TestSafeNormalizeRowsNumpy:
    """Tests for safe_normalize_rows_numpy function."""

    def test_normal_normalization(self):
        """Test row normalization with normal values."""
        matrix = np.array([[1.0, 2.0, 3.0], [2.0, 2.0, 2.0]])
        result = safe_normalize_rows_numpy(matrix)
        expected_row1 = np.array([1.0, 2.0, 3.0]) / 6.0
        expected_row2 = np.array([2.0, 2.0, 2.0]) / 6.0
        assert np.allclose(result[0], expected_row1)
        assert np.allclose(result[1], expected_row2)
        # Check rows sum to 1
        assert np.allclose(result.sum(axis=1), [1.0, 1.0])

    def test_zero_row_normalization(self, matrix_with_zeros):
        """Test row normalization with zero-sum rows."""
        result = safe_normalize_rows_numpy(matrix_with_zeros, fill_value=0.0)
        # Row 0: [1, 2, 3] / 6 = [0.1667, 0.3333, 0.5]
        # Row 1: [0, 0, 0] / 0 = [0, 0, 0]
        # Row 2: [2, 2, 2] / 6 = [0.3333, 0.3333, 0.3333]
        # Row 3: [0, 0, 0] / 0 = [0, 0, 0]
        assert np.allclose(result[1], [0.0, 0.0, 0.0])
        assert np.allclose(result[3], [0.0, 0.0, 0.0])
        assert np.allclose(result.sum(axis=1), [1.0, 0.0, 1.0, 0.0])

    def test_dtype_preservation(self):
        """Test that output is float32."""
        matrix = np.array([[1.0, 2.0, 3.0]], dtype=np.float64)
        result = safe_normalize_rows_numpy(matrix)
        assert result.dtype == np.float32

    def test_custom_fill_value(self):
        """Test normalization with custom fill value for zero rows."""
        matrix = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
        result = safe_normalize_rows_numpy(matrix, fill_value=0.5)
        # Row 0 should be filled with 0.5
        assert np.allclose(result[0], [0.5, 0.5, 0.5])
        # Row 1 should normalize properly
        assert np.allclose(result[1], [1.0 / 3, 1.0 / 3, 1.0 / 3])


class TestEnsureTorchDtype:
    """Tests for ensure_torch_dtype function."""

    def test_numpy_to_torch(self):
        """Test conversion from numpy to torch."""
        arr = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        result = ensure_torch_dtype(arr)
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.float32

    def test_torch_dtype_conversion(self):
        """Test conversion of torch tensor dtype."""
        tensor = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
        result = ensure_torch_dtype(tensor, dtype=torch.float32)
        assert result.dtype == torch.float32

    def test_list_to_torch(self):
        """Test conversion from list to torch."""
        lst = [1.0, 2.0, 3.0]
        result = ensure_torch_dtype(lst)
        assert isinstance(result, torch.Tensor)
        assert result.dtype == torch.float32

    def test_custom_dtype(self):
        """Test with custom dtype."""
        arr = np.array([1.0, 2.0, 3.0])
        result = ensure_torch_dtype(arr, dtype=torch.float64)
        assert result.dtype == torch.float64


class TestCheckForNanInf:
    """Tests for check_for_nan_inf function."""

    def test_normal_tensor(self):
        """Test with normal values - should return False."""
        tensor = torch.tensor([1.0, 2.0, 3.0])
        result = check_for_nan_inf(tensor)
        assert result is False

    def test_nan_detection(self):
        """Test detection of NaN values."""
        tensor = torch.tensor([1.0, float("nan"), 3.0])
        result = check_for_nan_inf(tensor)
        assert result is True

    def test_inf_detection(self):
        """Test detection of Inf values."""
        tensor = torch.tensor([1.0, float("inf"), 3.0])
        result = check_for_nan_inf(tensor)
        assert result is True

    def test_negative_inf_detection(self):
        """Test detection of negative Inf values."""
        tensor = torch.tensor([1.0, float("-inf"), 3.0])
        result = check_for_nan_inf(tensor)
        assert result is True

    def test_nan_and_inf(self):
        """Test detection of both NaN and Inf."""
        tensor = torch.tensor([float("nan"), float("inf"), 3.0])
        result = check_for_nan_inf(tensor)
        assert result is True


class TestIntegrationDivisionByZero:
    """Integration tests for the division by zero fix (Issue #17)."""

    def test_tf_expression_normalization_with_zeros(self):
        """Simulate TF expression normalization with zero-sum rows."""
        # Simulate RNA TF values where some cells have no TF expression
        rna_tf_vals = np.array(
            [[10.0, 20.0, 30.0], [0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [0.0, 0.0, 0.0]], dtype=NUMPY_DTYPE
        )

        # This is what the old code would do (and fail)
        # median_cell = np.median(rna_tf_vals.sum(axis=1))
        # rna_tf_vals = median_cell * (rna_tf_vals / rna_tf_vals.sum(axis=1, keepdims=True))
        # ^ This would produce NaN for rows with zero sum

        # New safe approach
        median_cell = np.median(rna_tf_vals.sum(axis=1))
        rna_tf_vals_normalized = safe_normalize_rows_numpy(rna_tf_vals, fill_value=0.0)
        result = median_cell * rna_tf_vals_normalized

        # Check no NaN or Inf
        assert not np.isnan(result).any()
        assert not np.isinf(result).any()

        # Check zero rows remain zero
        assert np.allclose(result[1], [0.0, 0.0, 0.0])
        assert np.allclose(result[3], [0.0, 0.0, 0.0])

    def test_min_max_normalization_with_constant_values(self):
        """Test min-max normalization when all values are the same."""
        topic_tf = torch.tensor([[5.0, 5.0, 5.0], [1.0, 2.0, 3.0]])

        preds_tf_min, _ = torch.min(topic_tf, dim=1, keepdim=True)
        preds_tf_max, _ = torch.max(topic_tf, dim=1, keepdim=True)

        # Old approach would produce NaN for first row
        # result = (topic_tf - preds_tf_min) / (preds_tf_max - preds_tf_min + 1e-9)

        # New safe approach
        result = safe_divide_torch(topic_tf - preds_tf_min, preds_tf_max - preds_tf_min, fill_value=0.0)

        # Check no NaN or Inf
        assert not torch.isnan(result).any()
        assert not torch.isinf(result).any()

        # First row should be all zeros (since max == min)
        assert torch.allclose(result[0], torch.zeros(3))

        # Second row should be normalized properly
        expected_row2 = torch.tensor([0.0, 0.5, 1.0])
        assert torch.allclose(result[1], expected_row2)
