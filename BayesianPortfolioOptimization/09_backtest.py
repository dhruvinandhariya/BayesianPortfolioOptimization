"""
=========================================================
Bayesian Portfolio Optimization

Phase 9

Portfolio Backtesting Engine

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class BacktestEngine:
    """
    Backtesting Engine

    Loads:
        - Portfolio Weights
        - Historical Returns

    Computes:
        - Portfolio Returns
        - Portfolio Value
        - Performance Metrics
    """

    def __init__(self):

        self.initial_investment = 100000

        self.trading_days = 252

        self.returns = None

        self.portfolio = None

        self.weights = None

        self.stocks = None

        self.daily_returns = None

        self.portfolio_value = None

        self.metrics = {}

        self.figure_folder = Path("reports/figures")

        self.table_folder = Path("reports/tables")

        self.figure_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.table_folder.mkdir(
            parents=True,
            exist_ok=True,
        )

    # --------------------------------------------------
    # Load Portfolio
    # --------------------------------------------------

    def load_portfolio(
        self,
        portfolio_file="reports/tables/maximum_sharpe_portfolio.csv",
    ):

        self.portfolio = pd.read_csv(
            portfolio_file
        )

        print("\nPortfolio Loaded")

        print(self.portfolio)

        # Remove zero-weight stocks

        self.portfolio = self.portfolio[
            self.portfolio["Weight"] > 0
        ]

        self.stocks = self.portfolio[
            "Stock"
        ].tolist()

        self.weights = self.portfolio[
            "Weight"
        ].values

        print("\nSelected Stocks")

        print(self.stocks)

    # --------------------------------------------------
    # Load Historical Returns
    # --------------------------------------------------

    def load_returns(
        self,
        file="data/processed/master_returns.csv",
    ):

        df = pd.read_csv(file)

        df["Date"] = pd.to_datetime(
            df["Date"]
        )

        self.returns = df

        print()

        print("Historical Returns Loaded")

        print(df.head())

    # --------------------------------------------------
    # Build Return Matrix
    # --------------------------------------------------

    def create_return_matrix(self):

        matrix = self.returns.pivot_table(

            index="Date",

            columns="Symbol",

            values="Log_Return",

        )

        matrix = matrix[
            self.stocks
        ]

        matrix = matrix.dropna()

        self.return_matrix = matrix

        print()

        print("Return Matrix Shape")

        print(matrix.shape)

        return matrix

    # --------------------------------------------------
    # Daily Portfolio Returns
    # --------------------------------------------------

    def calculate_portfolio_returns(self):

        self.daily_returns = (

            self.return_matrix

            @ self.weights

        )

        print()

        print("Daily Portfolio Returns")

        print(self.daily_returns.head())

        return self.daily_returns

    # --------------------------------------------------
    # Portfolio Value
    # --------------------------------------------------

    def calculate_portfolio_value(self):

        cumulative = np.exp(

            self.daily_returns.cumsum()

        )

        self.portfolio_value = (

            cumulative

            * self.initial_investment

        )

        print()

        print("Portfolio Value")

        print(self.portfolio_value.head())

        return self.portfolio_value
    # --------------------------------------------------
    # Performance Metrics
    # --------------------------------------------------

    def calculate_metrics(self):

        daily = self.daily_returns

        annual_return = daily.mean() * self.trading_days

        annual_volatility = daily.std() * np.sqrt(
            self.trading_days
        )

        sharpe = annual_return / annual_volatility

        cumulative = self.portfolio_value

        years = len(daily) / self.trading_days

        cagr = (

            cumulative.iloc[-1]

            / self.initial_investment

        ) ** (1 / years) - 1

        running_max = cumulative.cummax()

        drawdown = (

            cumulative - running_max

        ) / running_max

        max_drawdown = drawdown.min()

        self.metrics = {

            "Initial Investment":
                self.initial_investment,

            "Final Portfolio Value":
                cumulative.iloc[-1],

            "CAGR":
                cagr,

            "Annual Return":
                annual_return,

            "Annual Volatility":
                annual_volatility,

            "Sharpe Ratio":
                sharpe,

            "Maximum Drawdown":
                max_drawdown,

        }

        return drawdown

    # --------------------------------------------------
    # Save Metrics
    # --------------------------------------------------

    def save_metrics(self):

        metrics = pd.DataFrame(

            self.metrics.items(),

            columns=[

                "Metric",

                "Value"

            ]

        )

        metrics.to_csv(

            self.table_folder /

            "backtest_metrics.csv",

            index=False,

        )

        self.daily_returns.to_csv(

            self.table_folder /

            "daily_portfolio_returns.csv",

            header=["Daily Return"],

        )

        print()

        print(metrics)

    # --------------------------------------------------
    # Equity Curve
    # --------------------------------------------------

    def plot_equity_curve(self):

        plt.figure(

            figsize=(14,7)

        )

        plt.plot(

            self.portfolio_value,

            linewidth=2,

            label="Portfolio"

        )

        plt.title(

            "Portfolio Equity Curve"

        )

        plt.xlabel(

            "Date"

        )

        plt.ylabel(

            "Portfolio Value (₹)"

        )

        plt.grid(True)

        plt.legend()

        plt.tight_layout()

        plt.savefig(

            self.figure_folder /

            "equity_curve.png",

            dpi=300,

        )

        plt.close()

    # --------------------------------------------------
    # Drawdown Plot
    # --------------------------------------------------

    def plot_drawdown(

        self,

        drawdown,

    ):

        plt.figure(

            figsize=(14,6)

        )

        plt.fill_between(

            drawdown.index,

            drawdown.values,

            0,

            alpha=0.4,

        )

        plt.title(

            "Portfolio Drawdown"

        )

        plt.xlabel(

            "Date"

        )

        plt.ylabel(

            "Drawdown"

        )

        plt.grid(True)

        plt.tight_layout()

        plt.savefig(

            self.figure_folder /

            "drawdown_curve.png",

            dpi=300,

        )

        plt.close()

    # --------------------------------------------------
    # Run Pipeline
    # --------------------------------------------------

    def run(self):

        print("="*60)

        print("BACKTEST STARTED")

        print("="*60)

        self.create_return_matrix()

        self.calculate_portfolio_returns()

        self.calculate_portfolio_value()

        drawdown = self.calculate_metrics()

        self.save_metrics()

        self.plot_equity_curve()

        self.plot_drawdown(drawdown)

        print()

        print("="*60)

        print("BACKTEST COMPLETED")

        print("="*60)


# ==================================================
# Main
# ==================================================

def main():

    engine = BacktestEngine()

    engine.load_portfolio()

    engine.load_returns()

    engine.run()


if __name__ == "__main__":

    main()