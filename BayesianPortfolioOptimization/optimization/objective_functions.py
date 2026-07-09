import numpy as np


def portfolio_return(weights, expected_returns):
    """
    Portfolio expected annual return
    """
    return np.dot(weights, expected_returns)


def portfolio_variance(weights, covariance):
    """
    Portfolio variance
    """
    return np.dot(weights.T, np.dot(covariance, weights))


def portfolio_risk(weights, covariance):
    """
    Portfolio standard deviation (volatility)
    """
    return np.sqrt(portfolio_variance(weights, covariance))


def sharpe_ratio(weights, expected_returns, covariance, risk_free_rate):
    """
    Portfolio Sharpe Ratio
    """
    ret = portfolio_return(weights, expected_returns)

    risk = portfolio_risk(weights, covariance)

    return (ret - risk_free_rate) / risk


def negative_sharpe(weights, expected_returns, covariance, risk_free_rate):
    """
    Objective function for scipy.minimize()
    """
    return -sharpe_ratio(
        weights,
        expected_returns,
        covariance,
        risk_free_rate,
    )