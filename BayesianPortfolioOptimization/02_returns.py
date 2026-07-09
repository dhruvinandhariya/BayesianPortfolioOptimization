"""
====================================================
Bayesian Portfolio Optimization

Phase 2
Calculate Daily Returns

Author: Dhruvin Andhariya
====================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd


print("=" * 60)
print("Loading Price Data")
print("=" * 60)

# ----------------------------------------------------
# Read Master Price File
# ----------------------------------------------------

price_file = Path("data/raw/master_prices.parquet")

df = pd.read_parquet(price_file)

print(df.head())

print("\nRows :", len(df))

print("Stocks :", df["Symbol"].nunique())


# ----------------------------------------------------
# Sort Data
# ----------------------------------------------------

df = df.sort_values(
    ["Symbol", "Date"]
)

# ----------------------------------------------------
# Calculate Returns
# ----------------------------------------------------

df["Simple_Return"] = (
    df.groupby("Symbol")["Close"]
      .pct_change()
)

df["Log_Return"] = (
    df.groupby("Symbol")["Close"]
      .transform(
          lambda x: np.log(x / x.shift(1))
      )
)

# ----------------------------------------------------
# Remove First Row of Every Stock
# ----------------------------------------------------

df = df.dropna()

# ----------------------------------------------------
# Save
# ----------------------------------------------------

processed_folder = Path("data/processed")

processed_folder.mkdir(
    parents=True,
    exist_ok=True
)

output_file = (
    processed_folder /
    "master_returns.parquet"
)

df.to_parquet(
    output_file,
    index=False
)

df.to_csv(
    processed_folder /
    "master_returns.csv",
    index=False
)

# ----------------------------------------------------
# Summary
# ----------------------------------------------------

print("\n" + "=" * 60)

print("Return Calculation Complete")

print("=" * 60)

print(df.head())

print("\nRows :", len(df))

print("Stocks :", df["Symbol"].nunique())

print(
    "\nAverage Daily Return"
)

print(
    df.groupby("Symbol")["Log_Return"]
      .mean()
      .sort_values(
          ascending=False
      )
      .head(10)
)

print("\nSaved to")

print(output_file)