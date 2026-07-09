"""
=========================================================
Bayesian Portfolio Optimization

Markowitz Optimizer

Author : Dhruvin Andhariya
=========================================================
"""

import numpy as np
import pandas as pd

from scipy.optimize import minimize
import matplotlib.pyplot as plt
from pathlib import Path

class MarkowitzOptimizer:

    def __init__(
        self,
        expected_returns,
        covariance_matrix,
        risk_free_rate=0.07,
    ):

        self.expected_returns = np.array(expected_returns)

        self.covariance_matrix = np.array(covariance_matrix)

        self.risk_free_rate = risk_free_rate

        self.num_assets = len(expected_returns)

    # --------------------------------------------------

    def portfolio_return(self, weights):

        return np.dot(
            weights,
            self.expected_returns
        )

    # --------------------------------------------------

    def portfolio_variance(self, weights):

        return np.dot(
            weights.T,
            np.dot(
                self.covariance_matrix,
                weights
            )
        )

    # --------------------------------------------------

    def portfolio_risk(self, weights):

        return np.sqrt(
            self.portfolio_variance(weights)
        )

    # --------------------------------------------------

    def sharpe_ratio(self, weights):

        risk = self.portfolio_risk(weights)

        if risk == 0:
            return -np.inf

        return (
            self.portfolio_return(weights)
            - self.risk_free_rate
        ) / risk

    # --------------------------------------------------

    def negative_sharpe(self, weights):

        return -self.sharpe_ratio(weights)

    # --------------------------------------------------

    def weight_constraint(self):

        return {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1
        }

    # --------------------------------------------------

    def bounds(self):

        return tuple(
            (0, 1)
            for _ in range(self.num_assets)
        )

    # --------------------------------------------------

    def initial_weights(self):

        return np.ones(
            self.num_assets
        ) / self.num_assets

    # --------------------------------------------------

    def optimize_max_sharpe(self):

        result = minimize(

            self.negative_sharpe,

            self.initial_weights(),

            method="SLSQP",

            bounds=self.bounds(),

            constraints=self.weight_constraint(),

        )

        return result

    # --------------------------------------------------

    def optimize_min_variance(self):

        result = minimize(

            self.portfolio_risk,

            self.initial_weights(),

            method="SLSQP",

            bounds=self.bounds(),

            constraints=self.weight_constraint(),

        )

        return result

    # --------------------------------------------------

    def portfolio_summary(self, weights):

        return {

            "Return":

                self.portfolio_return(weights),

            "Risk":

                self.portfolio_risk(weights),

            "Sharpe":

                self.sharpe_ratio(weights)

        }

    # --------------------------------------------------

    def weights_dataframe(
        self,
        weights,
        stock_names,
    ):

        df = pd.DataFrame({

            "Stock": stock_names,

            "Weight": weights

        })

        df = df.sort_values(

            "Weight",

            ascending=False

        )

        return df.reset_index(drop=True)
    
    def efficient_frontier(
    self,
    num_points=100,
):
    
   #Generate the Efficient Frontier
    

        target_returns = np.linspace(
            self.expected_returns.min(),
            self.expected_returns.max(),
            num_points,
    )

        frontier_risk = []
        frontier_return = []
        frontier_weights = []

        bounds = self.bounds()
        initial = self.initial_weights()

        for target in target_returns:

            constraints = (
                self.weight_constraint(),
                {
                    "type": "eq",
                    "fun": lambda w, target=target:
                        self.portfolio_return(w) - target
                },
            )

            result = minimize(
                self.portfolio_risk,
                initial,
             method="SLSQP",
                bounds=bounds,
                constraints=constraints,
            )

            if result.success:

             frontier_risk.append(
                  self.portfolio_risk(result.x)
             )

             frontier_return.append(
                 self.portfolio_return(result.x)
             )

             frontier_weights.append(
                result.x
             )

        return (
            np.array(frontier_risk),
            np.array(frontier_return),
            frontier_weights,
    )
    def plot_frontier(
        self,
    frontier_risk,
    frontier_return,
    ):
    
    #Plot the Efficient Frontier
    

        figures = Path("reports/figures")
        figures.mkdir(parents=True, exist_ok=True)

        max_sharpe = self.optimize_max_sharpe()

        min_variance = self.optimize_min_variance()

        plt.figure(figsize=(12, 8))

        plt.plot(
            frontier_risk,
            frontier_return,
            color="blue",
            linewidth=2,
            label="Efficient Frontier",
        )

        plt.scatter(
            self.portfolio_risk(max_sharpe.x),
            self.portfolio_return(max_sharpe.x),
            color="red",
            marker="*",
            s=350,
            label="Maximum Sharpe",
        )

        plt.scatter(
            self.portfolio_risk(min_variance.x),
            self.portfolio_return(min_variance.x),
            color="green",
            marker="*",
            s=350,
            label="Minimum Variance",
        )

        plt.xlabel("Annual Risk (Volatility)")
        plt.ylabel("Annual Return")
        plt.title("Markowitz Efficient Frontier")

        plt.grid(True)
        plt.legend()

        plt.tight_layout()

        plt.savefig(
            figures / "efficient_frontier.png",
            dpi=300,
        )

        plt.show()
        
    def save_portfolios(
        self,
        stock_names,
    ):
   
    #Save Maximum Sharpe and Minimum Variance portfolios
   

        tables = Path("reports/tables")
        tables.mkdir(parents=True, exist_ok=True)

        max_sharpe = self.optimize_max_sharpe()

        min_variance = self.optimize_min_variance()

        sharpe_df = self.weights_dataframe(
            max_sharpe.x,
            stock_names,
        )

        min_df = self.weights_dataframe(
            min_variance.x,
            stock_names,
        )

        sharpe_df.to_csv(
            tables / "maximum_sharpe_portfolio.csv",
            index=False,
        )

        min_df.to_csv(
            tables / "minimum_variance_portfolio.csv",
            index=False,
        )

        return sharpe_df, min_df
    def plot_allocation(
        self,
        weights,
        stock_names,
        title,
    ):

    #Plot portfolio allocation
    

        figures = Path("reports/figures")
        figures.mkdir(parents=True, exist_ok=True)

        df = self.weights_dataframe(
            weights,
            stock_names,
        )

        # Show only allocations above 1%
        df = df[df["Weight"] > 0.01]

        plt.figure(figsize=(8, 8))

        plt.pie(
            df["Weight"],
            labels=df["Stock"],
            autopct="%1.1f%%",
            startangle=90,
        )

        plt.title(title)

        plt.tight_layout()

        filename = (
            title.lower()
            .replace(" ", "_")
            + ".png"
        )

        plt.savefig(
            figures / filename,
            dpi=300,
        )

        plt.show()