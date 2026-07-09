from bayesian.engine import BayesianEngine

engine = BayesianEngine()

engine.load_data()

summary = engine.fit_stock("BEL.NS")

print(summary)