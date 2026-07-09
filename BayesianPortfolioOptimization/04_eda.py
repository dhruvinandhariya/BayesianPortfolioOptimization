"""
=========================================================
Bayesian Portfolio Optimization

Phase 4 - Exploratory Data Analysis

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

# -------------------------------------------------------
# Create Figure Folder
# -------------------------------------------------------

figures = Path("reports/figures")

figures.mkdir(
    parents=True,
    exist_ok=True
)

# -------------------------------------------------------
# Load Data
# -------------------------------------------------------

returns = pd.read_parquet(
    "data/processed/master_returns.parquet"
)

statistics = pd.read_csv(
    "reports/tables/stock_statistics.csv",
    index_col=0
)

correlation = pd.read_csv(
    "reports/tables/correlation_matrix.csv",
    index_col=0
)

return_matrix = pd.read_parquet(
    "reports/tables/return_matrix.parquet"
)

print("Data Loaded Successfully")

# -------------------------------------------------------
# 1. Cumulative Returns
# -------------------------------------------------------

returns["Cumulative_Return"] = (
    returns.groupby("Symbol")["Simple_Return"]
    .transform(lambda x: (1 + x).cumprod())
)

plt.figure(figsize=(15,8))

for stock in returns["Symbol"].unique():

    temp = returns[
        returns["Symbol"] == stock
    ]

    plt.plot(
        temp["Date"],
        temp["Cumulative_Return"],
        alpha=0.7
    )

plt.title("Cumulative Returns")

plt.xlabel("Date")

plt.ylabel("Growth")

plt.grid(True)

plt.savefig(
    figures /
    "cumulative_returns.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# 2. Return Distribution
# -------------------------------------------------------

plt.figure(figsize=(12,6))

plt.hist(
    returns["Log_Return"],
    bins=100
)

plt.title("Distribution of Daily Log Returns")

plt.xlabel("Log Return")

plt.ylabel("Frequency")

plt.grid(True)

plt.savefig(
    figures /
    "return_distribution.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# 3. Correlation Heatmap
# -------------------------------------------------------

plt.figure(figsize=(14,12))

plt.imshow(
    correlation,
    interpolation="nearest"
)

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=90,
    fontsize=8
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns,
    fontsize=8
)

plt.title("Correlation Matrix")

plt.tight_layout()

plt.savefig(
    figures /
    "correlation_heatmap.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# 4. Rolling Volatility
# -------------------------------------------------------

rolling = (
    return_matrix
    .rolling(30)
    .std()
)

plt.figure(figsize=(15,8))

for stock in rolling.columns:

    plt.plot(
        rolling.index,
        rolling[stock],
        alpha=0.5
    )

plt.title("30-Day Rolling Volatility")

plt.xlabel("Date")

plt.ylabel("Volatility")

plt.grid(True)

plt.savefig(
    figures /
    "rolling_volatility.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# 5. Risk vs Return
# -------------------------------------------------------

plt.figure(figsize=(10,8))

plt.scatter(
    statistics["Annual Volatility"],
    statistics["Annual Return"]
)

for stock in statistics.index:

    plt.text(
        statistics.loc[stock,"Annual Volatility"],
        statistics.loc[stock,"Annual Return"],
        stock,
        fontsize=8
    )

plt.xlabel("Annual Volatility")

plt.ylabel("Annual Return")

plt.title("Risk vs Return")

plt.grid(True)

plt.savefig(
    figures /
    "risk_return.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------
# 6. Top Annual Returns
# -------------------------------------------------------

top = statistics.sort_values(
    "Annual Return",
    ascending=False
).head(10)

plt.figure(figsize=(10,6))

plt.bar(
    top.index,
    top["Annual Return"]
)

plt.xticks(rotation=45)

plt.title("Top 10 Annual Returns")

plt.tight_layout()

plt.savefig(
    figures /
    "top_returns.png",
    dpi=300
)

plt.close()

# -------------------------------------------------------

print("\n===================================")

print("EDA Completed Successfully")

print("===================================")

print("\nCharts Saved To")

print(figures)