"""Feature building for the 13-week store-item forecast.

Every feature is built from data at least `horizon` days before the target
date, so a forecast made at the start of a 13-week period never uses sales
from inside that period.
"""
import numpy as np
import pandas as pd

HORIZON = 91

FEATURES = ["store", "item", "weekday", "month", "dayofyear", "weekofyear",
            "lag_364", "lag_728", "roll7_364", "level_28", "yoy_ratio"]

LAGGED = ["lag_364", "lag_728", "roll7_364", "level_28", "level_28_ly"]


def load_sales(path="data/raw/train.csv"):
    df = pd.read_csv(path, parse_dates=["date"])
    return df.sort_values(["store", "item", "date"]).reset_index(drop=True)


def _lagged_features(sales_by_series, horizon):
    g = sales_by_series
    return pd.DataFrame({
        # same weekday one and two years earlier
        "lag_364": g.shift(364),
        "lag_728": g.shift(728),
        # 7-day average centred on the same date last year (d-367 ... d-361)
        "roll7_364": g.transform(lambda s: s.shift(361).rolling(7).mean()),
        # recent level: 28-day average ending `horizon` days before the target
        "level_28": g.transform(lambda s: s.shift(horizon).rolling(28).mean()),
        # the same 28-day window one year earlier
        "level_28_ly": g.transform(lambda s: s.shift(horizon + 364).rolling(28).mean()),
    })


def build_features(df, horizon=HORIZON):
    """Add calendar and lagged features to a sales table sorted by store, item, date."""
    df = df.copy()
    df["weekday"] = df["date"].dt.dayofweek
    df["month"] = df["date"].dt.month
    df["dayofyear"] = df["date"].dt.dayofyear
    df["weekofyear"] = df["date"].dt.isocalendar().week.astype(int)

    lagged = _lagged_features(df.groupby(["store", "item"])["sales"], horizon)
    df[LAGGED] = lagged[LAGGED].values
    df["yoy_ratio"] = (df["level_28"] / df["level_28_ly"]).replace([np.inf, -np.inf], np.nan)
    return df


def check_no_leak(df, test_start, horizon=HORIZON):
    """Hide all sales from test_start onwards, rebuild the lagged features and
    confirm the rows in the test window (test_start plus `horizon` days) are
    unchanged. Raises if not."""
    masked = df[["store", "item", "date", "sales"]].copy()
    masked.loc[masked["date"] >= test_start, "sales"] = np.nan
    rebuilt = _lagged_features(masked.groupby(["store", "item"])["sales"], horizon)
    test_end = test_start + pd.Timedelta(days=horizon)
    is_test = (df["date"] >= test_start) & (df["date"] < test_end)
    pd.testing.assert_frame_equal(
        df.loc[is_test, LAGGED].reset_index(drop=True),
        rebuilt.loc[is_test, LAGGED].reset_index(drop=True),
        check_dtype=False,
    )
