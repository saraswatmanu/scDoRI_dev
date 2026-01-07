"""
Numerical stability constants for scDoRI.

This module centralizes all epsilon values and numerical stability
constants used throughout the codebase to ensure consistency and
maintainability.
"""

# Epsilon values for numerical stability
EPSILON_DIVISION = 1e-9  # For safe division operations
EPSILON_LOG = 1e-8       # For log operations to avoid log(0)
EPSILON_SQRT = 1e-10     # For sqrt operations

# Epsilon for specific operations
EPSILON_NORMALIZE = 1e-9    # For normalization operations (sum, mean, etc.)
EPSILON_MIN_MAX = 1e-15     # For min/max normalization

# Clamp values
CLAMP_VALUE_DEFAULT = 1e-8  # Default clamp value for downstream analysis

# Data type specifications
NUMPY_DTYPE = "float32"     # Default numpy dtype
TORCH_DTYPE = "float32"     # Default torch dtype (as string)

# Constraint bounds
GENE_PEAK_FACTOR_MIN = 0.0
GENE_PEAK_FACTOR_MAX = 1.0
