# import pandas as pd

# print("=" * 50)
# print("STATISTICS")
# print("=" * 50)

# stats = pd.read_csv("reports/tables/stock_statistics.csv")

# print(stats.head())
# print()
# print(stats.columns.tolist())

# print("\n" + "=" * 50)
# print("COVARIANCE")
# print("=" * 50)

# cov = pd.read_csv("reports/tables/covariance_matrix.csv")

# print(cov.head())
# print()
# print(cov.columns.tolist())

# import arviz as az

# print(dir(az))

import arviz as az

print(hasattr(az, "plot_posterior"))