### Hi, I'm Liam

Second-year BSc Mathematics & BSc Econometrics student at the University of Groningen (graduating Feb 2029). I work on **market making and stochastic optimal control**.

- **Market making research:** exact Guéant–Lehalle–Fernandez-Tapia (GLFT) quotes and maximum likelihood estimation of fill intensities on Hyperliquid perpetual futures.
- **Quantitative Researcher at GIT Team Delta**, a student-run quant fund: funding basis trades, cross-venue event-contract arbitrage and the fund's market-data infrastructure.
- **Next:** extending GLFT to multiple quotes of variable size on both sides of the book, and testing it on order-book data.

**Repositories**
- [hyperliquid-research](https://github.com/Liam-Hauser/hyperliquid-research): the data and research groundwork for the GLFT work. A top-of-book and trade collector for Hyperliquid (exact fixed-point prices, explicit gaps, runs unattended for weeks), and a test of whether the random-maturity arbitrage of He et al. (*Fundamentals of Perpetual Futures*) holds up on Hyperliquid: it does without fees, but after taker fees it earns 0.2–2.6 % a year and roughly nothing out of sample, unlike the high post-fee Sharpe ratios the paper finds on Binance.
- [Local_Data_Collector](https://github.com/Liam-Hauser/Local_Data_Collector): streaming ETL from Theta Data and Alpha Vantage to CSV and PostgreSQL, without holding the dataset in memory.

Python · pandas · NumPy · SciPy · PostgreSQL / TimescaleDB · SQLAlchemy · pytest · LaTeX

[LinkedIn](https://www.linkedin.com/in/liam-hauser)
