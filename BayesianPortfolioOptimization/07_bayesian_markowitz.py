"""
=========================================================
Bayesian Portfolio Optimization

Phase 7

Bayesian Markowitz Portfolio Optimization

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import pandas as pd

from optimization.markowitz import MarkowitzOptimizer


# =========================================================
# Load Bayesian Statistics
# =========================================================

bayesian_stats = pd.read_csv(
    "reports/tables/bayesian_statistics.csv"
)

print("\nLoaded Bayesian Statistics")

print(bayesian_stats.head())


# =========================================================
# Load Covariance Matrix
# =========================================================

covariance = pd.read_csv(
    "reports/tables/covariance_matrix.csv",
    index_col=0,
)

print("\nLoaded Covariance Matrix")

print(covariance.head())


# =========================================================
# Keep only stocks present in both datasets
# =========================================================

common = bayesian_stats["Symbol"].isin(covariance.index)

bayesian_stats = bayesian_stats[common].reset_index(drop=True)

covariance = covariance.loc[
    bayesian_stats["Symbol"],
    bayesian_stats["Symbol"],
]


# =========================================================
# Expected Returns
# =========================================================

expected_returns = (
    bayesian_stats["Posterior Annual Mean"]
    .values
)

stock_names = (
    bayesian_stats["Symbol"]
    .tolist()
)


# =========================================================
# Create Optimizer
# =========================================================

optimizer = MarkowitzOptimizer(

    expected_returns=expected_returns,

    covariance_matrix=covariance.values,

)


# =========================================================
# Efficient Frontier
# =========================================================

risk, returns, weights = optimizer.efficient_frontier()

optimizer.plot_frontier(
    risk,
    returns,
)


# =========================================================
# Save Portfolios
# =========================================================

max_df, min_df = optimizer.save_portfolios(
    stock_names
)

print("\nMaximum Sharpe Portfolio\n")

print(max_df)

print("\nMinimum Variance Portfolio\n")

print(min_df)


# =========================================================
# Allocation Charts
# =========================================================

max_result = optimizer.optimize_max_sharpe()

min_result = optimizer.optimize_min_variance()

optimizer.plot_allocation(
    max_result.x,
    stock_names,
    "Bayesian Maximum Sharpe",
)

optimizer.plot_allocation(
    min_result.x,
    stock_names,
    "Bayesian Minimum Variance",
)

print("\nBayesian Portfolio Optimization Complete!")