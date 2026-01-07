"""
Tests for constants module.
"""

import numpy as np
import torch

from scdori._core.constants import (
    CLAMP_VALUE_DEFAULT,
    EPSILON_DIVISION,
    EPSILON_LOG,
    EPSILON_MIN_MAX,
    EPSILON_NORMALIZE,
    EPSILON_SQRT,
    GENE_PEAK_FACTOR_MAX,
    GENE_PEAK_FACTOR_MIN,
    NUMPY_DTYPE,
    TORCH_DTYPE,
)


def test_epsilon_values():
    """Test that epsilon values are reasonable."""
    assert EPSILON_DIVISION > 0
    assert EPSILON_LOG > 0
    assert EPSILON_SQRT > 0
    assert EPSILON_NORMALIZE > 0
    assert EPSILON_MIN_MAX > 0

    # Check ordering (some should be smaller than others for specific use cases)
    assert EPSILON_MIN_MAX < EPSILON_DIVISION
    assert EPSILON_SQRT < EPSILON_LOG


def test_clamp_values():
    """Test that clamp values are defined."""
    assert CLAMP_VALUE_DEFAULT > 0


def test_dtype_constants():
    """Test that dtype constants are valid."""
    assert NUMPY_DTYPE == "float32"
    assert TORCH_DTYPE == "float32"

    # Test that they can be used to create arrays/tensors
    arr = np.array([1.0, 2.0], dtype=NUMPY_DTYPE)
    assert arr.dtype == np.float32

    # torch.dtype needs actual dtype object, not string
    tensor = torch.tensor([1.0, 2.0], dtype=torch.float32)
    assert tensor.dtype == torch.float32


def test_constraint_bounds():
    """Test that constraint bounds are defined."""
    assert GENE_PEAK_FACTOR_MIN == 0.0
    assert GENE_PEAK_FACTOR_MAX == 1.0
    assert GENE_PEAK_FACTOR_MIN < GENE_PEAK_FACTOR_MAX
