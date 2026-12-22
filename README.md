# Liam Hauser

I'm in the second year of two bachelor's degrees, Mathematics and Econometrics, at the University of Groningen, and I'm working toward a career as a **quantitative researcher**. I focus on market making and stochastic optimal control, mostly in Python.

My average is 8.5/10 (on track for cum laude), with a 10 for Statistics and a 9.5 for both Probability Theory and Linear Algebra 2. I expect to graduate in February 2029.

[LinkedIn](https://www.linkedin.com/in/liam-hauser) · [l.d.hauser@student.rug.nl](mailto:l.d.hauser@student.rug.nl)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/live-dark.svg">
  <img src="assets/live-light.svg" width="100%" alt="Animation: simulated optimal bid and ask quotes moving around a mid price, with fills. A second chart shows the inventory.">
</picture>

## Optimal market-making quotes, solved exactly

How far from the mid price should a market maker quote when holding $q$ lots? In the model of [Guéant, Lehalle and Fernandez-Tapia](https://arxiv.org/abs/1105.3115), the Hamilton–Jacobi–Bellman equation reduces to a linear system. Far from the horizon, the optimal quotes follow from one eigenvector $f$ of a tridiagonal matrix, the one with the smallest eigenvalue $\lambda$. For the bid:

$$(\alpha q^2 - \lambda) f_q = \eta (f_{q+1} + f_{q-1}), \qquad \delta^{b}(q) = \frac{1}{\gamma}\ln\left(1+\frac{\gamma}{k}\right) + \frac{1}{k}\ln\frac{f_q}{f_{q+1}}$$

At large inventories the entries of $f$ are too small for a standard eigenvector routine to resolve. The quotes only need their ratios, so I take $\lambda$ from SciPy's tridiagonal solver and compute the ratios directly, from both ends to the middle:

```python
D = (alpha * q_vec**2 - lam) / eta

# r_vec[i] = f_{q+1} / f_q  for q = Q - 1 - j, j = 0, ..., 2Q - 1
r_vec = np.empty(2*Q)
r_vec[0] = 1.0 / D[0]
r_vec[-1] = D[-1]

for i in range(1,Q):
    r_vec[i] = 1.0 / (D[i] - r_vec[i -1])
    r_vec[2*Q - 1 - i] = D[2*Q - i] - 1.0 / r_vec[2*Q - i]
```

This is the solver behind the animation at the top: when inventory builds up, both quotes move down, which steers the position back to zero. With a limit of 100 lots, the recursion [matches a 60-digit solution](glft/test_exact_solver.py) to within 10⁻¹² ticks, while quotes from NumPy's dense eigenvector are off by more than a tick. [See the full solver](glft/exact_solver.py).

## Work

- **Market making on Hyperliquid** (private repository), with [Christian Abdalla](https://github.com/Christian070707), who builds the C++ trading infrastructure. I work on the models: the solver above, and maximum likelihood estimation of fill intensities in about 9 µs per fit. My thesis, in development, extends the model to several quotes of variable size on both sides of the book.
- **[hyperliquid-research](https://github.com/Liam-Hauser/hyperliquid-research):** a market-data collector and backtester with about 1,400 tests.
  - Perp–spot arbitrage: profitable on paper, almost entirely eaten by taker fees.
  - Weekend basis between perp exchanges: no edge found.
  - Full backtest grid cut from about 2 hours to 9.8 minutes.
- **[Local_Data_Collector](https://github.com/Liam-Hauser/Local_Data_Collector):** a desktop app that streams financial data to CSV and PostgreSQL without holding the dataset in memory.
- **Quantitative Researcher at GIT Team Delta**, a student-run quant fund: funding basis trades, cross-venue event-contract arbitrage and the fund's market-data infrastructure.

**Tools:** Python, NumPy, SciPy, pandas, PostgreSQL / TimescaleDB, SQLAlchemy, pytest, LaTeX
