"""A priori binary64 defect of coeff80 on every physical-time prefix.

See CELLS.md for the contract, including one rounding of the source chart.
"""
from math import sqrt

_U = 2.0**-53
_PAD = 1.0 + 2.0**-32


def _range(values, count):
    if not 1 <= len(values) <= count:
        raise ValueError("invalid halfstep count")
    low = 1.0
    high = 0.0
    for item in values:
        v = float(item)
        if not 2.0**-14 <= v <= 2.0**-3:
            raise ValueError("invalid halfstep")
        low = min(low, v)
        high = max(high, v)
    return low, high


def defect(steps, poles):
    """Upper A_N for all leading rectangles of coeff80, including the inputs.

    For each time t, sum_i |error(d_it)|²/p_i <= A_N² sum_{j<=t} |2H_j c_j|²/H_j.
    Inputs are real binary64 halfstep vectors with combined ratio at most 64.
    Costs O(N+M) time and O(1) extra memory, once per design.
    """
    hmin, hmax = _range(steps, 256)
    pmin, pmax = _range(poles, 512)
    if max(hmax, pmax) > 64.0 * min(hmin, pmin):
        raise ValueError("joined halfstep ratio exceeds 64")
    spread = max(abs(hmin - pmax) / sqrt(hmin * pmax),
                 abs(hmax - pmin) / sqrt(hmax * pmin))
    cell = 0.0 if spread == 0.0 else 1.0 + 4.01 * spread
    depth = len(steps) + len(poles) - 1
    return _PAD * (_U * (2.01 + depth * cell))
