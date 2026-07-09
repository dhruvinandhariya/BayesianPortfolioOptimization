"""
=========================================================
Bayesian Portfolio Optimization

Phase 8

Monte Carlo Portfolio Simulation

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =========================================================
# Configuration
# =========================================================

INITIAL_INVESTMENT = 100000  # ₹1 Lakh

NUM_SIMULATIONS = 10000

TRADING_DAYS = 252

np.random.seed(42)


# =========================================================
# Create Output Folders
# =========================================================

figure_folder = Path("reports/figures")
table_folder = Path("reports/tables")

figure_folder.mkdir(parents=True, exist_ok=True)
table_folder.mkdir(parents=True, exist_ok=True)


# =========================================================
# Load Bayesian Portfolio
# =========================================================

portfolio = pd.read_csv(
    "reports/tables/maximum_sharpe_portfolio.csv"
)

portfolio = portfolio[portfolio["Weight"] > 0]

print("\nPortfolio Allocation\n")

print(portfolio)


# =========================================================
# Load Bayesian Statistics
# =========================================================

stats = pd.read_csv(
    "reports/tables/bayesian_statistics.csv"
)


# =========================================================
# Load Covariance Matrix
# =========================================================

covariance = pd.read_csv(
    "reports/tables/covariance_matrix.csv",
    index_col=0,
)


# =========================================================
# Keep Selected Stocks
# =========================================================

stocks = portfolio["Stock"].tolist()

weights = portfolio["Weight"].values

stats = (
    stats
    .set_index("Symbol")
    .loc[stocks]
)

covariance = covariance.loc[
    stocks,
    stocks,
]


# =========================================================
# Daily Mean Returns
# =========================================================

mean_returns = (
    stats["Posterior Daily Mean"]
    .values
)

covariance_matrix = covariance.values


# =========================================================
# Monte Carlo Simulation
# =========================================================

simulation_results = np.zeros(
    (TRADING_DAYS, NUM_SIMULATIONS)
)

final_values = []


print("\nRunning Monte Carlo Simulation...\n")

for i in range(NUM_SIMULATIONS):

    simulated_returns = np.random.multivariate_normal(
        mean_returns,
        covariance_matrix,
        TRADING_DAYS,
    )

    portfolio_returns = simulated_returns @ weights

    portfolio_value = INITIAL_INVESTMENT * np.cumprod(
        1 + portfolio_returns
    )

    simulation_results[:, i] = portfolio_value

    final_values.append(
        portfolio_value[-1]
    )


final_values = np.array(final_values)


# =========================================================
# Statistics
# =========================================================

statistics = {

    "Initial Investment": INITIAL_INVESTMENT,

    "Mean Final Value": final_values.mean(),

    "Median Final Value": np.median(final_values),

    "Minimum Final Value": final_values.min(),

    "Maximum Final Value": final_values.max(),

    "Standard Deviation": final_values.std(),

    "5% VaR": np.percentile(
        final_values,
        5,
    ),

    "95% Percentile": np.percentile(
        final_values,
        95,
    ),

    "Probability of Profit":

        (
            final_values > INITIAL_INVESTMENT
        ).mean()

}


statistics_df = pd.DataFrame(

    statistics.items(),

    columns=["Metric", "Value"]

)


statistics_df.to_csv(

    table_folder /

    "monte_carlo_statistics.csv",

    index=False,

)


# =========================================================
# Plot Simulation Paths
# =========================================================

plt.figure(figsize=(14, 8))

plt.plot(
    simulation_results,
    linewidth=0.4,
)

plt.title(
    "Monte Carlo Portfolio Simulation"
)

plt.xlabel(
    "Trading Days"
)

plt.ylabel(
    "Portfolio Value (₹)"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(

    figure_folder /

    "monte_carlo_paths.png",

    dpi=300,

)

plt.close()


# =========================================================
# Distribution Plot
# =========================================================

plt.figure(figsize=(12, 7))

plt.hist(
    final_values,
    bins=60,
)

plt.axvline(

    statistics["Mean Final Value"],

    linestyle="--",

    linewidth=2,

    label="Mean",

)

plt.axvline(

    INITIAL_INVESTMENT,

    linestyle="--",

    linewidth=2,

    label="Initial Investment",

)

plt.legend()

plt.title(
    "Distribution of Final Portfolio Value"
)

plt.xlabel(
    "Portfolio Value (₹)"
)

plt.ylabel(
    "Frequency"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(

    figure_folder /

    "portfolio_distribution.png",

    dpi=300,

)

plt.close()


# =========================================================
# Print Results
# =========================================================

print("=" * 60)

print("Monte Carlo Simulation Complete")

print("=" * 60)

print(statistics_df)

print("\nResults saved successfully.")