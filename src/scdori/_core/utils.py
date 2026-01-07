import logging
import random
from collections.abc import Callable

import numpy as np
import torch

from .constants import EPSILON_DIVISION, EPSILON_NORMALIZE, NUMPY_DTYPE

logger = logging.getLogger(__name__)


def set_seed(seed=200):
    """
    Set the random seed for Python, NumPy, and PyTorch (including CUDA if available).

    Parameters
    ----------
    seed : int, optional
        The desired random seed. Default is 200.

    Returns
    -------
    None
        Modifies global states of Python, NumPy, and PyTorch seeds in place.

    Notes
    -----
    Useful for ensuring reproducible results across runs when training or testing
    the model. However, full reproducibility can still be subject to GPU hardware
    determinism settings.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}.")


def log_nb_positive(x, mu, theta, eps: float = 1e-8, log_fn: Callable = torch.log, lgamma_fn: Callable = torch.lgamma):
    """
    Compute the log-likelihood for a Negative Binomial (NB) distribution.

    This function is often used for modeling overdispersed count data in scRNA-seq.

    Parameters
    ----------
    x : torch.Tensor
        Observed count data, shape (batch_size, num_features).
    mu : torch.Tensor
        Mean of the negative binomial, must be > 0. Same shape as x.
    theta : torch.Tensor
        Inverse-dispersion (overdispersion) parameter, must be > 0. Same shape as x.
    eps : float, optional
        A small constant for numerical stability in logarithms. Default is 1e-8.
    log_fn : callable, optional
        A function to take the logarithm, typically `torch.log`. Default is `torch.log`.
    lgamma_fn : callable, optional
        A function for computing log-gamma, typically `torch.lgamma`. Default is `torch.lgamma`.

    Returns
    -------
    torch.Tensor
        Element-wise log-likelihood of shape (batch_size, num_features).

    """
    log = log_fn
    lgamma = lgamma_fn
    log_theta_mu_eps = log(theta + mu + eps)
    res = (
        theta * (log(theta + eps) - log_theta_mu_eps)
        + x * (log(mu + eps) - log_theta_mu_eps)
        + lgamma(x + theta)
        - lgamma(theta)
        - lgamma(x + 1)
    )

    return res


def safe_divide_torch(numerator, denominator, eps=None, fill_value=0.0):
    """
    Perform safe division for PyTorch tensors, avoiding division by zero.

    Parameters
    ----------
    numerator : torch.Tensor
        The numerator tensor.
    denominator : torch.Tensor
        The denominator tensor.
    eps : float, optional
        Small constant to add to denominator. If None, uses EPSILON_DIVISION.
    fill_value : float, optional
        Value to use where denominator is zero. Default is 0.0.

    Returns
    -------
    torch.Tensor
        Result of safe division.

    Examples
    --------
    >>> x = torch.tensor([1.0, 2.0, 3.0])
    >>> y = torch.tensor([2.0, 0.0, 3.0])
    >>> safe_divide_torch(x, y)
    tensor([0.5000, 0.0000, 1.0000])
    """
    if eps is None:
        eps = EPSILON_DIVISION

    # Create mask for zero denominators
    mask = torch.abs(denominator) < eps

    # Compute safe division
    safe_denom = torch.where(mask, torch.ones_like(denominator), denominator)
    result = numerator / safe_denom

    # Fill zero-denominator locations with fill_value
    result = torch.where(mask, torch.full_like(result, fill_value), result)

    return result


def safe_divide_numpy(numerator, denominator, eps=None, fill_value=0.0):
    """
    Perform safe division for NumPy arrays, avoiding division by zero.

    Parameters
    ----------
    numerator : np.ndarray
        The numerator array.
    denominator : np.ndarray
        The denominator array.
    eps : float, optional
        Small constant to add to denominator. If None, uses EPSILON_DIVISION.
    fill_value : float, optional
        Value to use where denominator is zero. Default is 0.0.

    Returns
    -------
    np.ndarray
        Result of safe division with explicit float32 dtype.

    Examples
    --------
    >>> x = np.array([1.0, 2.0, 3.0])
    >>> y = np.array([2.0, 0.0, 3.0])
    >>> safe_divide_numpy(x, y)
    array([0.5, 0.0, 1.0], dtype=float32)
    """
    if eps is None:
        eps = EPSILON_DIVISION

    # Ensure inputs are numpy arrays with correct dtype
    numerator = np.asarray(numerator, dtype=NUMPY_DTYPE)
    denominator = np.asarray(denominator, dtype=NUMPY_DTYPE)

    # Use np.divide with where parameter for safe division
    result = np.zeros_like(numerator, dtype=NUMPY_DTYPE)
    mask = np.abs(denominator) >= eps
    np.divide(numerator, denominator, out=result, where=mask)

    # Fill locations where mask is False with fill_value
    result[~mask] = fill_value

    return result


def safe_normalize_rows_numpy(matrix, eps=None, fill_value=0.0):
    """
    Safely normalize each row of a matrix to sum to 1, handling zero-sum rows.

    Parameters
    ----------
    matrix : np.ndarray
        Matrix to normalize, shape (n_rows, n_cols).
    eps : float, optional
        Small constant for numerical stability. If None, uses EPSILON_NORMALIZE.
    fill_value : float, optional
        Value to use for zero-sum rows. Default is 0.0.

    Returns
    -------
    np.ndarray
        Row-normalized matrix with explicit float32 dtype.

    Examples
    --------
    >>> x = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [2.0, 2.0, 2.0]])
    >>> safe_normalize_rows_numpy(x)
    array([[0.16666667, 0.33333334, 0.5       ],
           [0.        , 0.        , 0.        ],
           [0.33333334, 0.33333334, 0.33333334]], dtype=float32)
    """
    if eps is None:
        eps = EPSILON_NORMALIZE

    matrix = np.asarray(matrix, dtype=NUMPY_DTYPE)
    row_sums = matrix.sum(axis=1, keepdims=True)
    return safe_divide_numpy(matrix, row_sums, eps=eps, fill_value=fill_value)


def ensure_torch_dtype(tensor, dtype=None):
    """
    Ensure a tensor or numpy array is converted to torch tensor with correct dtype.

    Parameters
    ----------
    tensor : torch.Tensor or np.ndarray
        Input tensor or array.
    dtype : torch.dtype, optional
        Target dtype. If None, uses torch.float32.

    Returns
    -------
    torch.Tensor
        Tensor with correct dtype.

    Examples
    --------
    >>> x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    >>> ensure_torch_dtype(x)
    tensor([1., 2., 3.])
    """
    if dtype is None:
        dtype = torch.float32

    if isinstance(tensor, np.ndarray):
        return torch.from_numpy(tensor).to(dtype=dtype)
    elif isinstance(tensor, torch.Tensor):
        return tensor.to(dtype=dtype)
    else:
        return torch.tensor(tensor, dtype=dtype)


def check_for_nan_inf(tensor, name="tensor"):
    """
    Check if a tensor contains NaN or Inf values and log a warning.

    Parameters
    ----------
    tensor : torch.Tensor
        Tensor to check.
    name : str, optional
        Name of the tensor for logging purposes.

    Returns
    -------
    bool
        True if NaN or Inf detected, False otherwise.
    """
    has_nan = torch.isnan(tensor).any().item()
    has_inf = torch.isinf(tensor).any().item()

    if has_nan or has_inf:
        logger.warning(
            f"{name} contains {'NaN' if has_nan else ''}"
            f"{' and ' if has_nan and has_inf else ''}"
            f"{'Inf' if has_inf else ''} values!"
        )
        return True
    return False
