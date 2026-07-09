"""
=========================================================
Bayesian Portfolio Optimization

Phase 6A

Bayesian Inference for BEL.NS

Author : Dhruvin Andhariya
=========================================================
"""

from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import pandas as pd
import pymc as pm

# ----------------------------------------------------
# Create Output Folders
# ----------------------------------------------------

figures = Path("reports/figures")
tables = Path("reports/tables")
traces = Path("reports/traces")

figures.mkdir(parents=True, exist_ok=True)
tables.mkdir(parents=True, exist_ok=True)
traces.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------
# Load Returns
# ----------------------------------------------------

df = pd.read_parquet(
    "data/processed/master_returns.parquet"
)

stock = "BEL.NS"

returns = (
    df[df["Symbol"] == stock]
    ["Log_Return"]
    .values
)

print("=" * 60)
print("Stock :", stock)
print("Observations :", len(returns))
print("=" * 60)

# ----------------------------------------------------
# Bayesian Model
# ----------------------------------------------------

with pm.Model() as model:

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

    trace = pm.sample(
    draws=2000,
    tune=1000,
    chains=2,
    cores=1,          # <-- IMPORTANT
    target_accept=0.95,
    random_seed=42,
    return_inferencedata=True,
)

# ----------------------------------------------------
# Summary
# ----------------------------------------------------

summary = az.summary(
    trace,
    var_names=["mu", "sigma"],
)

print(summary)

summary.to_csv(
    tables / "BEL_bayesian_summary.csv"
)

# ----------------------------------------------------
# Posterior Plot
# ----------------------------------------------------

# az.plot_posterior(
#     trace,
#     var_names=["mu"],
# )

plt.tight_layout()

plt.savefig(
    figures / "BEL_posterior_mu.png",
    dpi=300,
)

plt.close()

# ----------------------------------------------------
# Trace Plot
# ----------------------------------------------------

# az.plot_trace(
#     trace,
#     var_names=["mu", "sigma"],
# )

plt.tight_layout()

plt.savefig(
    figures / "BEL_trace_plot.png",
    dpi=300,
)

plt.close()

# ----------------------------------------------------
# Save Trace
# ----------------------------------------------------

trace.to_netcdf(
    traces / "BEL_trace.nc"
)

print("\nBayesian analysis completed successfully!")

print("\nPosterior mean of μ:")
print(summary.loc["mu", "mean"])

print("\nPosterior mean of σ:")
print(summary.loc["sigma", "mean"])