"""Reproduce the main result of notebook 03 in one command.

    python run.py

Builds the features, checks for leakage, chooses the number of trees on the
validation period, scores the Q4 2017 test period and saves
reports/model_results.csv.
"""
import pandas as pd

from src.evaluate import evaluate
from src.features import FEATURES, build_features, check_no_leak, load_sales
from src.model import choose_trees, split, train

TEST_START = pd.Timestamp("2017-10-02")


def main():
    df = build_features(load_sales())
    check_no_leak(df, TEST_START)
    print("Leak check passed")

    model_df = df.dropna(subset=["lag_364"])
    fit, val, train_all, test = split(model_df, TEST_START)

    best_n, curve = choose_trees(fit, val)
    print(f"Best number of trees: {best_n} | validation MAE: {min(curve):.2f}")

    model = train(train_all, best_n)
    test["pred_model"] = model.predict(test[FEATURES])

    results = pd.DataFrame({
        "Same day last year (baseline)": evaluate(test["sales"], test["lag_364"]),
        "Gradient boosting": evaluate(test["sales"], test["pred_model"]),
    }).T.round(2)
    results.to_csv("reports/model_results.csv")
    print(results)


if __name__ == "__main__":
    main()
