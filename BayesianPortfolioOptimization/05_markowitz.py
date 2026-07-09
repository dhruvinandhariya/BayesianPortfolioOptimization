"""
=========================================================
Bayesian Portfolio Optimization

Phase 5 - Markowitz Portfolio Optimization

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ----------------------------------------------------
# Create Output Folder
# ----------------------------------------------------

figures = Path("reports/figures")
tables = Path("reports/tables")

figures.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------
# Load Data
# ----------------------------------------------------

stats = pd.read_csv(
    "reports/tables/stock_statistics.csv",
    index_col=0
)

cov = pd.read_csv(
    "reports/tables/covariance_matrix.csv",
    index_col=0
)

returns = stats["Annual Return"].values

covariance = cov.values

stocks = stats.index.tolist()

n = len(stocks)

risk_free_rate = 0.07

# ----------------------------------------------------
# Monte Carlo Portfolio Generation
# ----------------------------------------------------

np.random.seed(42)

num_portfolios = 10000

portfolio_return = []

portfolio_risk = []

portfolio_sharpe = []

portfolio_weights = []

for _ in range(num_portfolios):

    weights = np.random.random(n)

    weights /= np.sum(weights)

    ret = np.dot(weights, returns)

    risk = np.sqrt(
        np.dot(
            weights.T,
            np.dot(covariance, weights)
        )
    )

    sharpe = (ret - risk_free_rate) / risk

    portfolio_return.append(ret)

    portfolio_risk.append(risk)

    portfolio_sharpe.append(sharpe)

    portfolio_weights.append(weights)

# ----------------------------------------------------
# Convert to DataFrame
# ----------------------------------------------------

portfolios = pd.DataFrame({

    "Return": portfolio_return,

    "Risk": portfolio_risk,

    "Sharpe": portfolio_sharpe

})

# ----------------------------------------------------
# Best Portfolios
# ----------------------------------------------------

max_sharpe = portfolios["Sharpe"].idxmax()

min_risk = portfolios["Risk"].idxmin()

best_sharpe_weights = portfolio_weights[max_sharpe]

best_min_weights = portfolio_weights[min_risk]

# ----------------------------------------------------
# Save Portfolio Weights
# ----------------------------------------------------

sharpe_df = pd.DataFrame({

    "Stock": stocks,

    "Weight": best_sharpe_weights

})

minrisk_df = pd.DataFrame({

    "Stock": stocks,

    "Weight": best_min_weights

})

sharpe_df.to_csv(
    tables /
    "max_sharpe_portfolio.csv",
    index=False
)

minrisk_df.to_csv(
    tables /
    "minimum_variance_portfolio.csv",
    index=False
)

# ----------------------------------------------------
# Plot Efficient Frontier
# ----------------------------------------------------

plt.figure(figsize=(12,8))

plt.scatter(

    portfolio_risk,

    portfolio_return,

    c=portfolio_sharpe,

    cmap="viridis",

    s=5

)

plt.colorbar(label="Sharpe Ratio")

plt.scatter(

    portfolio_risk[max_sharpe],

    portfolio_return[max_sharpe],

    color="red",

    s=250,

    marker="*",

    label="Maximum Sharpe"

)

plt.scatter(

    portfolio_risk[min_risk],

    portfolio_return[min_risk],

    color="blue",

    s=250,

    marker="*",

    label="Minimum Variance"

)

plt.xlabel("Risk")

plt.ylabel("Expected Return")

plt.title("Efficient Frontier")

plt.legend()

plt.grid(True)

plt.savefig(

    figures /

    "efficient_frontier.png",

    dpi=300

)

plt.close()

print("="*60)

print("Markowitz Optimization Completed")

print("="*60)

print("\nMaximum Sharpe Portfolio")

print(sharpe_df.sort_values("Weight",ascending=False).head(10))

print("\nMinimum Variance Portfolio")

print(minrisk_df.sort_values("Weight",ascending=False).head(10))