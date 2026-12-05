import pandas as pd


def evaluate(actual, pred):
    """MAE in units, WAPE % and bias % (positive = forecast too high)."""
    err = (actual - pred).abs()
    return pd.Series({
        "MAE": err.mean(),
        "WAPE %": err.sum() / actual.sum() * 100,
        "Bias %": (pred.sum() - actual.sum()) / actual.sum() * 100,
    })
