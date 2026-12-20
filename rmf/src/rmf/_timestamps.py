"""Integer nanosecond arithmetic used at data and label boundaries."""
import numpy as np


def elapsed_ns(later, earlier) -> np.ndarray:
    """Exact difference of ordered int64 timestamps, including distances above INT64_MAX.

    Callers check ordering separately when it is not already guaranteed.
    """
    return np.subtract(np.asarray(later, dtype=np.int64).view(np.uint64),
                       np.asarray(earlier, dtype=np.int64).view(np.uint64))


def within_ns(later, earlier, limit: int) -> np.ndarray:
    """Test a nonnegative age without signed overflow or float promotion."""
    return (later >= earlier) & (elapsed_ns(later, earlier) <= np.uint64(min(limit, 2**64 - 1)))
