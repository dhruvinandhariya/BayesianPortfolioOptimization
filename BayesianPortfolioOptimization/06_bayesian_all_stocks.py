"""
====================================================
Phase 6

Bayesian Analysis
(All Stocks)
====================================================
"""

from bayesian.engine import BayesianEngine


def main():

    engine = BayesianEngine(

        draws=1000,

        tune=500,

        chains=2,

        cores=1,

    )

    engine.load_data()

    engine.fit_all()

    engine.summary()

    engine.save_results()


if __name__ == "__main__":

    main()