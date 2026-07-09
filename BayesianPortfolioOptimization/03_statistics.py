"""
=========================================================
Bayesian Portfolio Optimization

Phase 3 - Statistical Analysis

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd

# -------------------------------------------------------
# Create Output Folders
# -------------------------------------------------------

tables_folder = Path("reports/tables")

tables_folder.mkdir(
    parents=True,
    exist_ok=True
)

# -------------------------------------------------------
# Load Returns
# -------------------------------------------------------

returns = pd.read_parquet(
    "data/processed/master_returns.parquet"
)

print("=" * 60)
print("Loaded Return Dataset")
print("=" * 60)

print(returns.head())

# -------------------------------------------------------
# Create Return Matrix
# -------------------------------------------------------

return_matrix = returns.pivot(
    index="Date",
    columns="Symbol",
    values="Log_Return"
)

print("\nReturn Matrix Shape :", return_matrix.shape)

# Save for future phases
return_matrix.to_parquet(
    tables_folder / "return_matrix.parquet"
)

# -------------------------------------------------------
# Daily Statistics
# -------------------------------------------------------

daily_mean = return_matrix.mean()

daily_std = return_matrix.std()

# -------------------------------------------------------
# Annualized Statistics
# -------------------------------------------------------

annual_return = daily_mean * 252

annual_volatility = daily_std * np.sqrt(252)

risk_free_rate = 0.07

sharpe = (
    annual_return - risk_free_rate
) / annual_volatility

# -------------------------------------------------------
# Higher Moments
# -------------------------------------------------------

skewness = return_matrix.skew()

kurtosis = return_matrix.kurt()

# -------------------------------------------------------
# Build Statistics Table
# -------------------------------------------------------

statistics = pd.DataFrame({

    "Daily Mean Return": daily_mean,

    "Daily Volatility": daily_std,

    "Annual Return": annual_return,

    "Annual Volatility": annual_volatility,

    "Sharpe Ratio": sharpe,

    "Skewness": skewness,

    "Kurtosis": kurtosis

})

statistics = statistics.round(6)

print("\n")
print(statistics.head())

# -------------------------------------------------------
# Covariance Matrix
# -------------------------------------------------------

covariance = return_matrix.cov()

# -------------------------------------------------------
# Correlation Matrix
# -------------------------------------------------------

correlation = return_matrix.corr()

# -------------------------------------------------------
# Save Everything
# -------------------------------------------------------

statistics.to_csv(
    tables_folder /
    "stock_statistics.csv"
)

covariance.to_csv(
    tables_folder /
    "covariance_matrix.csv"
)

correlation.to_csv(
    tables_folder /
    "correlation_matrix.csv"
)

print("\n=========================================")

print("Statistics Generated Successfully")

print("=========================================")

print(f"\nStocks : {len(statistics)}")

print(
    "\nTop 10 Annual Returns"
)

print(
    statistics["Annual Return"]
    .sort_values(
        ascending=False
    )
    .head(10)
)

print(
    "\nTop 10 Sharpe Ratios"
)

print(
    statistics["Sharpe Ratio"]
    .sort_values(
        ascending=False
    )
    .head(10)
)

print("\nSaved in reports/tables/")