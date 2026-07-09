import numpy as np

from scipy.optimize import minimize

from optimization.objective_functions import (
    portfolio_risk,
    negative_sharpe,
)


def optimize_max_sharpe(
    expected_returns,
    covariance,
    risk_free_rate=0.07,
):

    n = len(expected_returns)

    initial_weights = np.ones(n) / n

    bounds = tuple((0, 1) for _ in range(n))

    constraints = (
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1,
        },
    )

    result = minimize(
        negative_sharpe,
        initial_weights,
        args=(
            expected_returns,
            covariance,
            risk_free_rate,
        ),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    return result


def optimize_min_variance(
    expected_returns,
    covariance,
):

    n = len(expected_returns)

    initial_weights = np.ones(n) / n

    bounds = tuple((0, 1) for _ in range(n))

    constraints = (
        {
            "type": "eq",
            "fun": lambda w: np.sum(w) - 1,
        },
    )

    result = minimize(
        portfolio_risk,
        initial_weights,
        args=(covariance,),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )

    return result