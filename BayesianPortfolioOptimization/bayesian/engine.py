"""
=========================================================
Bayesian Portfolio Optimization

Bayesian Engine

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path
import time

import arviz as az
import pandas as pd
import pymc as pm

from tqdm import tqdm
import traceback

class BayesianEngine:
    """
    Bayesian inference engine for estimating
    posterior expected returns of stocks.
    """

    def __init__(
        self,
        model="normal",
        draws=1000,
        tune=500,
        chains=2,
        cores=1,
        random_seed=42,
        target_accept=0.95,
    ):

        self.model = model
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.cores = cores
        self.random_seed = random_seed
        self.target_accept = target_accept

        self.data = None
        self.results = []

    # ----------------------------------------------------
    # Load Dataset
    # ----------------------------------------------------

    def load_data(
        self,
        file="data/processed/master_returns.parquet",
    ):

        self.data = pd.read_parquet(file)

        print(f"\nLoaded {len(self.data)} rows.")

        print(
            f"Found {self.data['Symbol'].nunique()} stocks."
        )

    # ----------------------------------------------------
    # Get Stock Returns
    # ----------------------------------------------------

    def get_stock_returns(
        self,
        symbol,
    ):

        returns = (
            self.data[
                self.data["Symbol"] == symbol
            ]["Log_Return"]
            .dropna()
            .values
        )

        return returns

    # ----------------------------------------------------
    # Build Bayesian Model
    # ----------------------------------------------------

    def build_model(
        self,
        returns,
    ):

        with pm.Model():

            if self.model.lower() == "normal":

                mu = pm.Normal(
                    "mu",
                    mu=0,
                    sigma=0.02,
                )

                sigma = pm.HalfNormal(
                    "sigma",
                    sigma=0.02,
                )

                pm.Normal(
                    "returns",
                    mu=mu,
                    sigma=sigma,
                    observed=returns,
                )

            else:

                raise ValueError(
                    f"Unknown model: {self.model}"
                )

            trace = pm.sample(
                draws=self.draws,
                tune=self.tune,
                chains=self.chains,
                cores=self.cores,
                random_seed=self.random_seed,
                target_accept=self.target_accept,
                progressbar=False,
                return_inferencedata=True,
            )

        return trace

    # ----------------------------------------------------
    # Extract Statistics
    # ----------------------------------------------------

    def extract_statistics(
    self,
    symbol,
    summary,
    observations,
):
    # """
    # Extract Bayesian statistics from ArviZ summary.
    # Compatible with different ArviZ versions.
    # """

    # Convert all columns to numeric where possible
        summary = summary.apply(pd.to_numeric, errors="coerce")

        mu = summary.loc["mu"]
        sigma = summary.loc["sigma"]

        # Different ArviZ versions use different names
        if "eti89_lb" in summary.columns:
            lower = mu["eti89_lb"]
            upper = mu["eti89_ub"]

        elif "hdi_3%" in summary.columns:
            lower = mu["hdi_3%"]
            upper = mu["hdi_97%"]

        else:
            lower = float("nan")
            upper = float("nan")

        result = {
            "Symbol": symbol,
            "Observations": int(observations),

            "Posterior Daily Mean": float(mu["mean"]),
            "Posterior Annual Mean": float(mu["mean"]) * 252,

            "Posterior Daily Std": float(sigma["mean"]),
            "Posterior Annual Std": float(sigma["mean"]) * (252 ** 0.5),

            "Lower HDI": float(lower),
            "Upper HDI": float(upper),

            "R_hat": float(mu["r_hat"]),
            "ESS Bulk": float(mu["ess_bulk"]),
            "ESS Tail": float(mu["ess_tail"]),
        }

        return result

    def fit_stock(
    self,
    symbol,
):
        # """
        # Fit Bayesian model for a single stock.
        # """

        returns = self.get_stock_returns(symbol)

        if len(returns) < 30:
            print(f"{symbol}: Not enough observations.")
            return None

        trace = self.build_model(returns)

        summary = az.summary(
            trace,
            var_names=["mu", "sigma"],
        )

        print("\nSummary for:", symbol)
        print(summary)

        result = self.extract_statistics(
            symbol=symbol,
            summary=summary,
            observations=len(returns),
        )

        print("\nExtracted Statistics:")
        print(result)

        return result
    # ----------------------------------------------------
    # Fit All Stocks
    # ----------------------------------------------------

    def fit_all(self):
        """
        Fit Bayesian model for every stock
        """

        if self.data is None:
            raise ValueError(
                "Please call load_data() first."
            )

        symbols = sorted(
            self.data["Symbol"].dropna().unique().tolist()
        )
        

        self.results = []

        start_time = time.time()

        print("\n" + "=" * 60)
        print("Running Bayesian Inference")
        print("=" * 60)

        for symbol in tqdm(symbols):

            # for symbol in tqdm(symbols):
    
            print(f"\nProcessing {symbol}")

            result = self.fit_stock(symbol)

            
            print(type(result))
            print(result)
            if result is not None:
                self.results.append(result)
                
        self.results = pd.DataFrame(
            self.results
        )
        print(self.results)
        print(self.results.shape)
        elapsed = time.time() - start_time

        print("\n" + "=" * 60)

        print(
            f"Completed in {elapsed:.2f} seconds"
        )

        print("=" * 60)
        print(f"SUCCESS -> {symbol}")
        return self.results

    # ----------------------------------------------------
    # Save Results
    # ----------------------------------------------------

    def save_results(
        self,
        folder="reports/tables",
    ):

        if len(self.results) == 0:

            raise ValueError(
                "No results available."
            )

        folder = Path(folder)

        folder.mkdir(
            parents=True,
            exist_ok=True,
        )

        file = folder / "bayesian_statistics.csv"

        self.results.to_csv(
            file,
            index=False,
        )

        print(f"\nSaved results to\n{file}")

    # ----------------------------------------------------
    # Load Results
    # ----------------------------------------------------

    def load_results(
        self,
        file="reports/tables/bayesian_statistics.csv",
    ):

        return pd.read_csv(file)

    # ----------------------------------------------------
    # Print Summary
    # ----------------------------------------------------

    def summary(self):

        if len(self.results) == 0:

            print("No Bayesian results found.")

            return

        print("\nTop 10 Stocks by Posterior Annual Return\n")

        print(

            self.results

            .sort_values(

                "Posterior Annual Mean",

                ascending=False,

            )

            .head(10)

        )


# =====================================================
# Standalone Test
# =====================================================

if __name__ == "__main__":

    engine = BayesianEngine(

        draws=500,

        tune=250,

        chains=2,

        cores=1,

    )

    engine.load_data()

    engine.fit_all()

    engine.summary()

    engine.save_results()