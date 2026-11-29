"""Vectorized Negative-binomial quantiles.

This nbinom_ppf is faster than calling scipy.stats.nbinom.ppf when most entries
are small. It uses chunking to avoid a increasing the memory footprint by too
much relative to scipy.
"""
import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import nbinom


def nbinom_ppf(
    u: ArrayLike,
    r: ArrayLike,
    p: ArrayLike,
    max_count: int = 32,
    cdf_guard: float = 1e-12,
    chunk: int = 1 << 16,
) -> np.ndarray:
    """Vectorized version of ```scipy.stats.nbinom.ppf(u, r, p)```

    The basic idea of this function is to compute the CDF for all entries of a
    matrix at once, using the fact that we have many repeated 0's, 1's, ... and
    other low counts in single cell data. This is done by incrementing the CDF
    across integers up to max_count across (using the r and p matrices to
    compute the probability). On each increment k -> k + 1, we check whether the
    entries of u lie above the CDF, in which case those entries are set to k.
    After reaching max_count, we compute the remaining entries using scipy.

    One subtlety is that we need to use float64 to agree with scipy. So we
    internally convert type to float64 and only convert back to the input type
    on return.

    Parameters
    ----------
    u, r, p : array_like
        Matrices of quantile levels and negative-binomial parameters.
    max_count : int
        Largest k for which we'll compute the CDF before reverting to scipy.
    cdf_guard : float
        A buffer so that values close to the CDF value at 32 are still passed to
        scipy.
    chunk : int
        The number of entries we compute at a time, to keep the memory
        comparable to the original scipy call.
    """
    # format the inputs and initialize the results
    u, r, p = np.broadcast_arrays(u, r, p)
    shape = u.shape
    u, r, p = u.ravel(), r.ravel(), p.ravel()
    out = np.full(u.shape, np.nan)

    # perform the vectorized evaluations across separate chunks
    if u.dtype == np.float64:
        for lo in range(0, u.size, chunk):
            part = slice(lo, lo + chunk)
            walk(out[part], u[part], r[part], p[part], max_count, cdf_guard)

    # for entries above max_count, we use the original scipy code
    todo = np.isnan(out)
    if todo.any():
        out[todo] = nbinom.ppf(u[todo], r[todo], p[todo])
    return out.reshape(shape)


def walk(out, u, r, p, max_count=32, cdf_guard=1e-12):
    """Vectorized evaluation of negative binomial quantiles

    We evaluate the CDFs for each entry from 0 to max_count and keep track of
    when they cross u. Those are set to k in the first step of the loop below.
    We keep reducing ```idx``` as CDF entries cross u and exit either once
    max_count has been reached or once idx is empty. We only use the
    vectorization trick for u, r, and p that are not too extreme, these are
    stored in the ```walkable``` vector below. You can read a full "explainer"
    at this link:

    https://drive.google.com/file/d/1wvJVscxZSkuk-zctjYvRl8_qM6dmeoE_/view?usp=sharing

    ``max_count`` and ``cdf_guard`` are as in :func:`nbinom_ppf`.
    """
    # Flatten the arrays. Mass starts at F^{-1}(0) = p ** r
    walkable = (0 < u) & (u < 1) & (1e-3 <= r) & (r <= 1e3) & (0 < p) & (p < 1)
    idx = np.flatnonzero(walkable)
    r64, p64 = r[idx].astype(np.float64), p[idx].astype(np.float64)
    q, mass = 1 - p64, p64 ** r64

    gap = mass - u[idx]
    for k in range(max_count + 1):
        out[idx[gap > cdf_guard]] = k

        # "live" entries are still noticeably smaller than u
        live = gap < -cdf_guard
        idx, r64, q, mass, gap = idx[live], r64[live], q[live], mass[live], gap[live]
        if not idx.size:
            break

        # recursion to compute the negbin CDF of k + 1 from k
        mass = mass * (r64 + k) / (k + 1) * q
        gap = gap + mass
