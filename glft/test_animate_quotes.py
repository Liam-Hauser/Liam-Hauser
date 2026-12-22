"""Checks the simulation behind the moving picture: python -m pytest glft."""
from itertools import islice

import numpy as np

from animate_quotes import PARAMETERS, brownian_bridge, fills_until_flat, simulate_fills
from exact_solver import exact_recursion_quotes


def test_time_spent_at_each_inventory_is_the_squared_eigenvector():
    """Detailed balance: buy rate(q) / sell rate(q+1) = (f_{q+1} / f_q)^2, so the long-run share of time is f_q^2."""
    *_, ratios = exact_recursion_quotes(**PARAMETERS, return_lam_r=True)  # f_{q+1} / f_q for q = Q-1, ..., -Q
    f = np.concatenate([[1.0], np.cumprod(1 / ratios)])  # f_Q, ..., f_{-Q}
    expected = f**2 / np.sum(f**2)

    Q = PARAMETERS["Q"]
    time_at = np.zeros(2 * Q + 1)
    previous_s = 0.0
    for fill in islice(simulate_fills(PARAMETERS, np.random.default_rng(0)), 200_000):
        time_at[Q - fill.inventory_before] += fill.time_s - previous_s
        previous_s = fill.time_s
    np.testing.assert_allclose(time_at / previous_s, expected, atol=0.01)


def test_tape_ends_where_it_began():
    rng = np.random.default_rng(1)
    fills = fills_until_flat(simulate_fills(PARAMETERS, rng), minimum_s=50)
    assert fills[-1].inventory_after == 0 and fills[-1].time_s >= 50
    assert all(a.inventory_after == b.inventory_before for a, b in zip(fills, fills[1:]))
    path = brownian_bridge(np.linspace(0, 10, 101), 0.4, rng)
    assert path[0] == 0 and abs(path[-1]) < 1e-12 and np.ptp(path) > 0
