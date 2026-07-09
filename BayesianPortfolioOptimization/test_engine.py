# from bayesian.engine import BayesianEngine

# engine = BayesianEngine()

# print(dir(engine))

import pandas as pd

df = pd.read_csv("data/processed/master_returns.csv")

print(df.columns.tolist())

print(df.head())