"""Training helpers: time-based splits and choosing the number of trees."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.features import FEATURES, HORIZON

PARAMS = dict(
    loss="absolute_error",
    learning_rate=0.05,
    max_leaf_nodes=63,
    min_samples_leaf=50,
    categorical_features=[f in ("store", "item") for f in FEATURES],
    early_stopping=False,
    random_state=42,
)


def split(model_df, test_start, horizon=HORIZON):
    """Fit / validation / train-all / test frames for one forecast origin.
    Validation is the `horizon` days just before the test period."""
    test_start = pd.Timestamp(test_start)
    val_start = test_start - pd.Timedelta(days=horizon)
    test_end = test_start + pd.Timedelta(days=horizon)
    d = model_df["date"]
    return (
        model_df[d < val_start],
        model_df[(d >= val_start) & (d < test_start)],
        model_df[d < test_start],
        model_df[(d >= test_start) & (d < test_end)].copy(),
    )


def choose_trees(fit, val, max_trees=800, **overrides):
    """Train on the fit period and return (best tree count, validation MAE curve)."""
    params = {**PARAMS, **overrides}
    model = HistGradientBoostingRegressor(max_iter=max_trees, **params)
    model.fit(fit[FEATURES], fit["sales"])
    curve = [np.mean(np.abs(val["sales"] - p)) for p in model.staged_predict(val[FEATURES])]
    return int(np.argmin(curve)) + 1, curve


def train(train_all, n_trees, **overrides):
    params = {**PARAMS, **overrides}
    model = HistGradientBoostingRegressor(max_iter=n_trees, **params)
    return model.fit(train_all[FEATURES], train_all["sales"])
