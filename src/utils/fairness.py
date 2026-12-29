"""Fairness metrics used by DisasterSim v2.

The environment imports ``gini_coefficient`` from this module when computing
the cross-area Gini of rescue rates.
"""

from __future__ import annotations

import numpy as np


def gini_coefficient(x) -> float:
    """Return the Gini coefficient of a non-negative 1-D array.

    Returns 0.0 for an empty array, a single element, or an all-zero array
    (the environment treats "everyone has the same rescue rate, including 0"
    as zero inequality).
    """
    values = np.asarray(x, dtype=np.float64).ravel()
    if values.size <= 1:
        return 0.0
    mean = float(values.mean())
    if mean == 0.0:
        return 0.0
    if np.any(values < 0):
        raise ValueError("gini_coefficient expects non-negative values")
    mad = np.abs(np.subtract.outer(values, values)).mean()
    return float(0.5 * (mad / mean))
