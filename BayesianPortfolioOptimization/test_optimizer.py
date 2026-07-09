import pandas as pd

from optimization.markowitz import MarkowitzOptimizer

stats = pd.read_csv(
    "reports/tables/stock_statistics.csv"
)

cov = pd.read_csv(
    "reports/tables/covariance_matrix.csv",
    index_col=0
)

expected = stats["Annual Return"].values

stocks = stats["Symbol"].tolist()

optimizer = MarkowitzOptimizer(
    expected,
    cov.values
)

result = optimizer.optimize_max_sharpe()

print(result.success)

print()

print(
    optimizer.portfolio_summary(
        result.x
    )
)

print()

print(
    optimizer.weights_dataframe(
        result.x,
        stocks
    ).head(10)
)

risk, ret, weights = optimizer.efficient_frontier()

optimizer.plot_frontier(
    risk,
    ret,
)

sharpe_df, min_df = optimizer.save_portfolios(
    stocks
)

print("\nMaximum Sharpe Portfolio\n")
print(sharpe_df.head(10))

print("\nMinimum Variance Portfolio\n")
print(min_df.head(10))

max_result = optimizer.optimize_max_sharpe()

min_result = optimizer.optimize_min_variance()

optimizer.plot_allocation(
    max_result.x,
    stocks,
    "Maximum Sharpe Portfolio",
)

optimizer.plot_allocation(
    min_result.x,
    stocks,
    "Minimum Variance Portfolio",
)