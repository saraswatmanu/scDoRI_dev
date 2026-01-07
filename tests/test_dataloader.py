"""
Tests for dataloader dtype handling and data processing.
"""

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp
import torch

from scdori._core.constants import NUMPY_DTYPE
from scdori._core.dataloader import create_minibatch


class TestDataloaderDtype:
    """Tests for Issue #15: Dtype handling in dataloader."""

    @pytest.fixture
    def mock_anndata_rna(self):
        """Create mock RNA AnnData."""
        X = np.random.rand(100, 50).astype(np.float64)  # Intentionally float64
        return ad.AnnData(X=X)

    @pytest.fixture
    def mock_anndata_atac(self):
        """Create mock ATAC AnnData."""
        X = np.random.randint(0, 20, size=(100, 30)).astype(np.int64)  # Intentionally int64
        return ad.AnnData(X=X)

    @pytest.fixture
    def mock_sparse_anndata_rna(self):
        """Create mock RNA AnnData with sparse matrix."""
        X = sp.csr_matrix(np.random.rand(100, 50).astype(np.float64))
        return ad.AnnData(X=X)

    @pytest.fixture
    def mock_sparse_anndata_atac(self):
        """Create mock ATAC AnnData with sparse matrix."""
        X = sp.csr_matrix(np.random.randint(0, 20, size=(100, 30)).astype(np.int64))
        return ad.AnnData(X=X)

    def test_dtype_consistency_dense(self, mock_anndata_rna, mock_anndata_atac, device):
        """Test that all outputs have consistent float32 dtype (dense arrays)."""
        batch_size = 10
        index_matrix = torch.arange(batch_size)
        num_cells = np.ones((100, 1))
        tf_indices = np.array([0, 1, 2, 3, 4])
        encoding_batch_onehot = np.eye(2)[[0] * 50 + [1] * 50]

        input_matrix, tf_exp, library_size_value, num_cells_value, input_batch = create_minibatch(
            device, index_matrix, mock_anndata_rna, mock_anndata_atac, num_cells, tf_indices, encoding_batch_onehot
        )

        # All tensors should be float32
        assert input_matrix.dtype == torch.float32
        assert tf_exp.dtype == torch.float32
        assert library_size_value.dtype == torch.float32
        assert num_cells_value.dtype == torch.float32
        assert input_batch.dtype == torch.float32

    def test_dtype_consistency_sparse(self, mock_sparse_anndata_rna, mock_sparse_anndata_atac, device):
        """Test that all outputs have consistent float32 dtype (sparse arrays)."""
        batch_size = 10
        index_matrix = torch.arange(batch_size)
        num_cells = np.ones((100, 1))
        tf_indices = np.array([0, 1, 2, 3, 4])
        encoding_batch_onehot = np.eye(2)[[0] * 50 + [1] * 50]

        input_matrix, tf_exp, library_size_value, num_cells_value, input_batch = create_minibatch(
            device,
            index_matrix,
            mock_sparse_anndata_rna,
            mock_sparse_anndata_atac,
            num_cells,
            tf_indices,
            encoding_batch_onehot,
        )

        # All tensors should be float32
        assert input_matrix.dtype == torch.float32
        assert tf_exp.dtype == torch.float32
        assert library_size_value.dtype == torch.float32
        assert num_cells_value.dtype == torch.float32
        assert input_batch.dtype == torch.float32

    def test_atac_float_division(self, mock_anndata_atac, device):
        """Test that ATAC conversion uses float division, not integer division."""
        batch_size = 10
        index_matrix = torch.arange(batch_size)
        num_cells = np.ones((100, 1))
        tf_indices = np.array([0, 1, 2])
        encoding_batch_onehot = np.eye(2)[[0] * 50 + [1] * 50]

        # Create RNA anndata with same number of genes as TF indices (minimum 3)
        rna_anndata = ad.AnnData(X=np.random.rand(100, 50))

        input_matrix, _, _, _, _ = create_minibatch(
            device, index_matrix, rna_anndata, mock_anndata_atac, num_cells, tf_indices, encoding_batch_onehot
        )

        # Check that values are floats (if integer division was used, we'd see only .0 or .5)
        # With float division (x + 1) / 2, we can get values like 0.5, 1.5, 2.5, etc.
        atac_portion = input_matrix[:, 50:]  # ATAC is concatenated after RNA

        # At least some values should not be whole numbers if we used float division
        # (this is a probabilistic test, but with random data it should pass)
        fractional_parts = atac_portion - torch.floor(atac_portion)
        # Should have many values that are 0.5 (from odd numbers becoming n.5)
        has_half_values = (torch.abs(fractional_parts - 0.5) < 1e-6).any()
        assert has_half_values or (fractional_parts > 1e-6).any()

    def test_no_nan_inf_in_outputs(self, mock_anndata_rna, mock_anndata_atac, device):
        """Test that outputs don't contain NaN or Inf values."""
        batch_size = 10
        index_matrix = torch.arange(batch_size)
        num_cells = np.ones((100, 1))
        tf_indices = np.array([0, 1, 2, 3, 4])
        encoding_batch_onehot = np.eye(2)[[0] * 50 + [1] * 50]

        input_matrix, tf_exp, library_size_value, num_cells_value, input_batch = create_minibatch(
            device, index_matrix, mock_anndata_rna, mock_anndata_atac, num_cells, tf_indices, encoding_batch_onehot
        )

        # Check no NaN or Inf
        assert not torch.isnan(input_matrix).any()
        assert not torch.isinf(input_matrix).any()
        assert not torch.isnan(tf_exp).any()
        assert not torch.isinf(tf_exp).any()
        assert not torch.isnan(library_size_value).any()
        assert not torch.isinf(library_size_value).any()
        assert not torch.isnan(num_cells_value).any()
        assert not torch.isinf(num_cells_value).any()
        assert not torch.isnan(input_batch).any()
        assert not torch.isinf(input_batch).any()

    def test_output_shapes(self, mock_anndata_rna, mock_anndata_atac, device):
        """Test that output shapes are correct."""
        batch_size = 10
        num_genes = 50
        num_peaks = 30
        num_tfs = 5
        num_batches = 2

        index_matrix = torch.arange(batch_size)
        num_cells = np.ones((100, 1))
        tf_indices = np.array([0, 1, 2, 3, 4])
        encoding_batch_onehot = np.eye(num_batches)[[0] * 50 + [1] * 50]

        input_matrix, tf_exp, library_size_value, num_cells_value, input_batch = create_minibatch(
            device, index_matrix, mock_anndata_rna, mock_anndata_atac, num_cells, tf_indices, encoding_batch_onehot
        )

        assert input_matrix.shape == (batch_size, num_genes + num_peaks)
        assert tf_exp.shape == (batch_size, num_tfs)
        assert library_size_value.shape == (batch_size, 2)
        assert num_cells_value.shape == (batch_size, 1)
        assert input_batch.shape == (batch_size, num_batches)

    def test_device_placement(self, mock_anndata_rna, mock_anndata_atac):
        """Test that tensors are placed on the correct device."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        batch_size = 10
        index_matrix = torch.arange(batch_size)
        num_cells = np.ones((100, 1))
        tf_indices = np.array([0, 1, 2, 3, 4])
        encoding_batch_onehot = np.eye(2)[[0] * 50 + [1] * 50]

        input_matrix, tf_exp, library_size_value, num_cells_value, input_batch = create_minibatch(
            device, index_matrix, mock_anndata_rna, mock_anndata_atac, num_cells, tf_indices, encoding_batch_onehot
        )

        assert input_matrix.device.type == device.type
        assert tf_exp.device.type == device.type
        assert library_size_value.device.type == device.type
        assert num_cells_value.device.type == device.type
        assert input_batch.device.type == device.type
