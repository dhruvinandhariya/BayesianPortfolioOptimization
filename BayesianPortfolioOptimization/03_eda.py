from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

figures = Path("reports/figures")

figures.mkdir(
    parents=True,
    exist_ok=True
)

df = pd.read_parquet(
    "data/processed/master_returns.parquet"
)

print(df.head())

plt.figure(figsize=(15,8))

for symbol in df["Symbol"].unique():

    stock = df[
        df["Symbol"] == symbol
    ]

    plt.plot(
        stock["Date"],
        stock["Close"],
        alpha=0.5
    )

plt.title("Stock Price History")

plt.xlabel("Date")

plt.ylabel("Price")

plt.savefig(
    figures / "price_history.png",
    dpi=300
)

plt.show()

df["Cumulative_Return"] = (
    df.groupby("Symbol")
      ["Simple_Return"]
      .transform(
          lambda x: (1+x).cumprod()
      )
)

plt.figure(figsize=(15,8))

for symbol in df["Symbol"].unique():

    stock = df[
        df["Symbol"] == symbol
    ]

    plt.plot(
        stock["Date"],
        stock["Cumulative_Return"],
        alpha=0.5
    )

plt.title("Cumulative Returns")

plt.savefig(
    figures /
    "cumulative_returns.png",
    dpi=300
)

plt.show()

plt.figure(figsize=(12,6))

plt.hist(
    df["Log_Return"],
    bins=100
)

plt.title("Daily Log Returns")

plt.xlabel("Return")

plt.ylabel("Frequency")

plt.savefig(
    figures /
    "return_distribution.png",
    dpi=300
)

plt.show()
returns = df.pivot(
    index="Date",
    columns="Symbol",
    values="Log_Return"
)
corr = returns.corr()
plt.figure(figsize=(14,10))

plt.imshow(
    corr,
    interpolation="nearest"
)

plt.colorbar()

plt.xticks(
    range(len(corr.columns)),
    corr.columns,
    rotation=90
)

plt.yticks(
    range(len(corr.columns)),
    corr.columns
)

plt.title("Correlation Matrix")

plt.tight_layout()

plt.savefig(
    figures /
    "correlation_heatmap.png",
    dpi=300
)

plt.show()