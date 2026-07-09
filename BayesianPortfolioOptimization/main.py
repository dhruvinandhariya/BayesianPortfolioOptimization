from pathlib import Path

import pandas as pd
import yaml
import yfinance as yf
from tqdm import tqdm


# --------------------------------------------------
# Read Config
# --------------------------------------------------

with open("config/settings.yaml", "r") as file:
    config = yaml.safe_load(file)


# --------------------------------------------------
# Read Portfolio
# --------------------------------------------------

portfolio = pd.read_csv("config/portfolio.csv")

symbols = portfolio["Symbol"].tolist()

print(f"\nFound {len(symbols)} stocks.\n")


# --------------------------------------------------
# Create Raw Folder
# --------------------------------------------------

raw_path = Path(config["paths"]["raw"])

raw_path.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# Download Data
# --------------------------------------------------

master = []

failed = []

for symbol in tqdm(symbols):

    try:

        data = yf.download(
            symbol,
            period=config["data"]["period"],
            interval=config["data"]["interval"],
            auto_adjust=config["data"]["auto_adjust"],
            progress=False,
        )

        if data.empty:

            failed.append(symbol)

            continue

        # Remove MultiIndex columns if present
        if isinstance(data.columns, pd.MultiIndex):

            data.columns = data.columns.get_level_values(0)

        data.reset_index(inplace=True)

        data["Symbol"] = symbol

        master.append(data)

    except Exception as e:

        print(f"{symbol} -> {e}")

        failed.append(symbol)


# --------------------------------------------------
# Combine Everything
# --------------------------------------------------

master = pd.concat(
    master,
    ignore_index=True
)

master = master[
    [
        "Date",
        "Symbol",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]
]

master.sort_values(
    ["Symbol", "Date"],
    inplace=True
)


# --------------------------------------------------
# Save
# --------------------------------------------------

master.to_parquet(
    raw_path / "master_prices.parquet",
    index=False,
)

master.to_csv(
    raw_path / "master_prices.csv",
    index=False,
)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("\n================================")

print("Download Complete")

print("================================")

print(f"Rows      : {len(master)}")

print(f"Stocks    : {master['Symbol'].nunique()}")

print(
    f"From      : {master['Date'].min().date()}"
)

print(
    f"To        : {master['Date'].max().date()}"
)

print(f"Failed    : {len(failed)}")

if failed:

    print("\nFailed Stocks")

    for stock in failed:

        print(stock)