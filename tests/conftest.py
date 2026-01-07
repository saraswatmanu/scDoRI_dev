"""
Pytest configuration and fixtures for scDoRI tests.
"""

import numpy as np
import pytest
import torch


@pytest.fixture
def simple_tensor():
    """Simple torch tensor for basic tests."""
    return torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])


@pytest.fixture
def simple_array():
    """Simple numpy array for basic tests."""
    return np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)


@pytest.fixture
def matrix_with_zeros():
    """Matrix with some zero rows for testing normalization."""
    return np.array(
        [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]], dtype=np.float32
    )


@pytest.fixture
def torch_matrix_with_zeros():
    """Torch matrix with some zero rows."""
    return torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]])


@pytest.fixture
def device():
    """Get available device (CUDA if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def small_model_dims():
    """Small model dimensions for testing."""
    return {
        "num_genes": 100,
        "num_peaks": 50,
        "num_tfs": 10,
        "num_topics": 5,
        "num_batches": 2,
        "dim_encoder1": 32,
        "dim_encoder2": 16,
    }
