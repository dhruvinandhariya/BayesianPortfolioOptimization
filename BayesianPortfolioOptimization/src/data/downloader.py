"""
=========================================================
Bayesian Portfolio Optimization

Module: downloader.py

Author: Dhruvin Andhariya

Description:
    Downloads historical stock data from Yahoo Finance
    and stores it as one master dataset.

=========================================================
"""

from pathlib import Path

import pandas as pd
import yfinance as yf
from tqdm import tqdm

from src.utils.config import Config


class Downloader:

    def __init__(self):

        self.cfg = Config()

        self.raw_path = Path(
            self.cfg.get("paths", "raw")
        )

        self.raw_path.mkdir(
            parents=True,
            exist_ok=True
        )

    # ------------------------------------------------ #

    def load_portfolio(self):

        portfolio = pd.read_csv(
            "config/portfolio.csv"
        )

        return portfolio

    # ------------------------------------------------ #

    def download_stock(self, symbol):

        data = yf.download(
            tickers=symbol,
            period=self.cfg.get("data", "period"),
            interval=self.cfg.get("data", "interval"),
            auto_adjust=self.cfg.get("data", "auto_adjust"),
            progress=False,
        )

        if data.empty:
            return None

        # Remove MultiIndex if present
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        # Move Date from index to column
        data.reset_index(inplace=True)

        # Add stock symbol
        data["Symbol"] = symbol

        return data

    # ------------------------------------------------ #

    def download_all(self):

        portfolio = self.load_portfolio()

        symbols = portfolio["Symbol"].tolist()

        all_data = []

        failed = []

        print("\nDownloading Historical Data...\n")

        for symbol in tqdm(symbols):

            try:

                df = self.download_stock(symbol)

                if df is None:

                    failed.append(symbol)

                    continue

                all_data.append(df)

            except Exception as e:

                print(f"\n{symbol} -> {e}")

                failed.append(symbol)

        if len(all_data) == 0:

            raise Exception("No stock data downloaded.")

        master = pd.concat(
            all_data,
            ignore_index=True
        )

        return master, failed

    # ------------------------------------------------ #

    def save(self, master):

        master.sort_values(
            ["Symbol", "Date"],
            inplace=True
        )

        master.to_parquet(
            self.raw_path / "master_prices.parquet",
            index=False,
        )

        master.to_csv(
            self.raw_path / "master_prices.csv",
            index=False,
        )

    # ------------------------------------------------ #

    def summary(self, master, failed):

        print("\n" + "=" * 60)

        print("DOWNLOAD SUMMARY")

        print("=" * 60)

        print(f"Rows           : {len(master)}")

        print(f"Stocks         : {master['Symbol'].nunique()}")

        print(
            f"Date Range     : "
            f"{master['Date'].min().date()} "
            f"to "
            f"{master['Date'].max().date()}"
        )

        print(f"Failed Stocks  : {len(failed)}")

        if failed:

            print("\nFailed Symbols:")

            for stock in failed:

                print(stock)

        print("=" * 60)

    # ------------------------------------------------ #

    def run(self):

        master, failed = self.download_all()

        self.save(master)

        self.summary(master, failed)


# ===================================================== #

if __name__ == "__main__":

    downloader = Downloader()

    downloader.run()