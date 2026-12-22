"""Checks the claims in the README: python -m pytest glft (needs numpy, scipy, mpmath, pytest)."""
from pathlib import Path
from textwrap import indent

import numpy as np
import pytest
from mpmath import mp, mpf, log

from exact_solver import exact_recursion_quotes

PAPER_PARAMETERS = dict(gamma=0.01, k=0.3, A=0.9, mid_price_vol=0.3)


def bid_distances_with_60_digits(Q: int, lam: float) -> np.ndarray:
    """Bid distances for inventory Q-1, ..., -Q from inverse iteration on M; lam only sets the shift."""
    mp.dps = 60
    gamma, k, A, sigma = (mpf(str(PAPER_PARAMETERS[name])) for name in ("gamma", "k", "A", "mid_price_vol"))
    alpha = k * gamma * sigma**2 / 2
    eta = A * (1 + gamma / k) ** (-(1 + k / gamma))
    n = 2 * Q + 1
    diagonal = [alpha * (Q - i) ** 2 - mpf(lam) + mpf("1e-9") for i in range(n)]
    f = [mpf(1)] * n
    for _ in range(12):
        c, y = [-eta / diagonal[0]], [f[0] / diagonal[0]]
        for i in range(1, n):
            pivot = diagonal[i] + eta * c[-1]
            y.append((f[i] + eta * y[-1]) / pivot)
            c.append(-eta / pivot)
        for i in range(n - 2, -1, -1):
            y[i] -= c[i] * y[i + 1]
        largest = max(y)
        f = [value / largest for value in y]
    return np.array([float(log(1 + gamma / k) / gamma - log(f[i] / f[i + 1]) / k) for i in range(n - 1)])


@pytest.mark.parametrize("Q", [5, 30, 100])
def test_recursion_matches_60_digit_solution(Q):
    _, bid, ask, lam, _ = exact_recursion_quotes(Q=Q, **PAPER_PARAMETERS, return_lam_r=True)
    expected = bid_distances_with_60_digits(Q, float(lam))
    np.testing.assert_allclose(bid[1:], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ask[:-1], expected[::-1], rtol=0, atol=1e-12)  # the problem is symmetric in q


def test_dense_eigenvector_loses_the_quotes_at_large_inventory():
    Q, gamma, k = 100, PAPER_PARAMETERS["gamma"], PAPER_PARAMETERS["k"]
    q, bid, _ = exact_recursion_quotes(Q=Q, **PAPER_PARAMETERS)
    alpha = k * gamma * PAPER_PARAMETERS["mid_price_vol"] ** 2 / 2
    eta = PAPER_PARAMETERS["A"] * (1 + gamma / k) ** (-(1 + k / gamma))
    M = np.diag(alpha * q.astype(float) ** 2) - eta * (np.eye(2 * Q + 1, k=1) + np.eye(2 * Q + 1, k=-1))
    f = np.abs(np.linalg.eigh(M)[1][:, 0])
    dense_bid = np.log(1 + gamma / k) / gamma - np.log(f[:-1] / f[1:]) / k
    assert np.max(np.abs(dense_bid - bid[1:])) > 1  # more than a whole tick


def test_code_in_readme_is_the_code_in_the_solver():
    folder = Path(__file__).resolve().parent
    readme = (folder.parent / "README.md").read_text(encoding="utf-8")
    excerpt = readme.split("```python\n")[1].split("```")[0]
    solver = (folder / "exact_solver.py").read_text(encoding="utf-8")
    assert indent(excerpt, "    ") in solver
