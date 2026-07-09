# BayesianPortfolioOptimization

# 📈 Bayesian Portfolio Optimization

A complete end-to-end **Bayesian Portfolio Optimization System** for the Indian Stock Market using **Modern Portfolio Theory**, **Bayesian Inference**, **Monte Carlo Simulation**, and **Backtesting**.

This project demonstrates how Bayesian statistics can be combined with classical portfolio optimization to estimate expected returns more robustly and construct optimized investment portfolios.

---

# 🚀 Features

- Historical stock data collection from Yahoo Finance
- Automatic data preprocessing
- Daily Simple & Log Return calculation
- Portfolio statistics computation
- Covariance Matrix generation
- Classical Markowitz Portfolio Optimization
- Bayesian Inference using PyMC
- Bayesian Markowitz Portfolio Optimization
- Monte Carlo Portfolio Simulation
- Portfolio Backtesting
- Interactive Streamlit Dashboard

---

# 📂 Project Structure

```
BayesianPortfolioOptimization/

│
├── app.py
│
├── main.py
│
├── 01_download.py
├── 02_returns.py
├── 03_statistics.py
├── 04_eda.py
├── 05_markowitz.py
├── 06_bayesian.py
├── 06_bayesian_all_stocks.py
├── 07_bayesian_markowitz.py
├── 08_monte_carlo.py
├── 09_backtest.py
│
├── bayesian/
│      engine.py
│
├── optimization/
│      markowitz.py
│
├── data/
│      raw/
│      processed/
│
├── reports/
│      figures/
│      tables/
│      traces/
│
└── src/
```

---

# 📊 Technologies Used

## Programming Language

- Python 3.13

---

## Data Analysis

- Pandas
- NumPy

---

## Data Collection

- yfinance

---

## Machine Learning / Statistics

- Bayesian Statistics
- Bayesian Inference
- Markowitz Portfolio Optimization
- Monte Carlo Simulation
- Backtesting

---

## Bayesian Modeling

- PyMC

---

## Optimization

- SciPy
- Mean-Variance Optimization
- Sharpe Ratio Optimization

---

## Visualization

- Matplotlib
- Plotly

---

## Dashboard

- Streamlit

---

## File Storage

- CSV
- Parquet

---

# 📈 Dataset

Historical stock prices downloaded directly from **Yahoo Finance**.

Each stock contains

- Date
- Open
- High
- Low
- Close
- Volume

Returns generated

- Simple Return
- Log Return

---

# Stocks Used

The project currently uses **30+ Indian stocks** from different sectors.

Examples

- BEL
- BSE
- CAMS
- CDSL
- HDFCBANK
- ICICIBANK
- RELIANCE
- TCS
- INFY
- ONGC
- SUNPHARMA
- SBIN
- LT
- MAZDOCK
- WAAREEENER
- NETWEB

The stock universe can easily be extended.

---

# Project Workflow

```
Download Historical Data
            │
            ▼
Calculate Returns
            │
            ▼
Portfolio Statistics
            │
            ▼
Covariance Matrix
            │
            ▼
Markowitz Optimization
            │
            ▼
Bayesian Inference
            │
            ▼
Bayesian Portfolio Optimization
            │
            ▼
Monte Carlo Simulation
            │
            ▼
Portfolio Backtesting
            │
            ▼
Interactive Dashboard
```

---

# Phase 1

## Historical Data Download

Downloads historical data using

- Yahoo Finance API

Stores data as

```
.parquet
```

---

# Phase 2

## Return Calculation

Calculates

### Simple Return

\[
R_t=\frac{P_t-P_{t-1}}{P_{t-1}}
\]

### Log Return

\[
R_t=\ln\left(\frac{P_t}{P_{t-1}}\right)
\]

---

# Phase 3

## Portfolio Statistics

Calculates

- Daily Mean Return
- Annual Return
- Daily Volatility
- Annual Volatility
- Sharpe Ratio
- Skewness
- Kurtosis
- Covariance Matrix

---

# Phase 4

## Exploratory Data Analysis

Visualizations

- Return Distribution
- Correlation Heatmap
- Volatility Analysis

---

# Phase 5

## Classical Markowitz Portfolio Optimization

Uses

- Mean Returns
- Covariance Matrix

Optimization Objectives

- Maximum Sharpe Ratio
- Minimum Variance

Libraries

- SciPy

Outputs

- Portfolio Allocation
- Efficient Frontier
- Portfolio Weights

---

# Phase 6

## Bayesian Inference

Uses

PyMC

Model

```
μ ~ Normal(0, 0.02)

σ ~ HalfNormal(0.02)

Returns ~ Normal(μ, σ)
```

Posterior Estimation

- Posterior Mean Return
- Posterior Volatility
- HDI
- ESS
- R-hat

Sampling

- NUTS Sampler (No-U-Turn Sampler)

---

# Phase 7

## Bayesian Markowitz Optimization

Instead of

Historical Mean Returns

Uses

Posterior Mean Returns

while keeping

Historical Covariance Matrix

Outputs

- Bayesian Maximum Sharpe Portfolio
- Bayesian Minimum Variance Portfolio

---

# Phase 8

## Monte Carlo Simulation

Generates

10,000 simulated portfolio paths

Outputs

- Portfolio Value Distribution
- Mean Final Portfolio Value
- Probability of Profit
- Value at Risk (VaR)
- Simulation Paths

---

# Phase 9

## Portfolio Backtesting

Calculates

- CAGR
- Annual Return
- Annual Volatility
- Sharpe Ratio
- Maximum Drawdown
- Final Portfolio Value

Produces

- Equity Curve
- Drawdown Curve

---

# Phase 10

## Interactive Dashboard

Built using

Streamlit

Features

- Portfolio Overview
- Dynamic Stock Selection
- Bayesian Statistics
- Monte Carlo Results
- Portfolio Backtesting
- Portfolio Allocation
- Interactive Charts

---

# Machine Learning Models Used

## Bayesian Model

Library

PyMC

Model

Bayesian Gaussian Model

Parameters

- Posterior Mean
- Posterior Standard Deviation

Inference

- MCMC
- NUTS Sampling

---

# Financial Models Used

- Modern Portfolio Theory
- Mean Variance Optimization
- Bayesian Portfolio Optimization
- Monte Carlo Simulation
- Portfolio Backtesting

---

# Optimization Objective

Maximize

Sharpe Ratio

Subject to

- Sum of Weights = 1
- Weight ≥ 0

---

# Output Files

```
reports/

tables/

statistics.csv

covariance_matrix.csv

bayesian_statistics.csv

maximum_sharpe_portfolio.csv

minimum_variance_portfolio.csv

monte_carlo_statistics.csv

backtest_metrics.csv

figures/

efficient_frontier.png

portfolio_distribution.png

monte_carlo_paths.png

equity_curve.png

drawdown_curve.png
```

---

# Installation

Clone repository

```bash
git clone https://github.com/yourusername/BayesianPortfolioOptimization.git
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# How to Run

## Run Complete Pipeline

```bash
python main.py
```

---

## Or Run Individual Phases

Download Data

```bash
python 01_download.py
```

Returns

```bash
python 02_returns.py
```

Statistics

```bash
python 03_statistics.py
```

EDA

```bash
python 04_eda.py
```

Markowitz

```bash
python 05_markowitz.py
```

Bayesian

```bash
python 06_bayesian_all_stocks.py
```

Bayesian Portfolio

```bash
python 07_bayesian_markowitz.py
```

Monte Carlo

```bash
python 08_monte_carlo.py
```

Backtesting

```bash
python 09_backtest.py
```

Dashboard

```bash
streamlit run app.py
```

---

# Future Improvements

- Black-Litterman Model
- Bayesian Covariance Estimation
- Portfolio Rebalancing
- Live Market Data
- Sector Filters
- Portfolio Constraints
- Transaction Cost Analysis
- Risk Contribution Analysis

---

# Author

## Dhruvin Andhariya

AI Engineer | Machine Learning | Data Science | Quantitative Finance

---

# License

This project is intended for educational and research purposes.
