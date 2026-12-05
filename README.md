# Demand Forecasting: 13-Week Store-Item Sales

**How many units will each store-item sell over the next 13 weeks, so stock and staffing can be planned?**

![Forecast vs actual](images/model_vs_actual.png)

## Key findings

1. **The model cuts forecast error by 29% against the best simple rule.** On a held-out final quarter (Oct to Dec 2017), WAPE fell from 15.30% ("same day last year") to **10.87%**. The typical miss per store-item per day fell from 8.34 to 5.93 units.
2. **It removes a systematic under-forecast.** The best baseline under-forecast by 4.15% (about 100,000 units over the quarter, a stock-out risk). The model's bias is -0.50% (about 12,400 units).
3. **The improvement is broad.** The model beats the baseline in every month, all 10 stores and all 50 items.
4. **Smoothing last year's pattern mattered most.** The most useful feature was a 7-day average around the same date last year, far ahead of a single day last year. Averaging removes day-to-day noise.
5. **December is the hardest month.** Sales drop suddenly at the start of December. Simple rules that copy recent weeks miss it completely. The model follows it, though December still has the highest error (12.1%).

## Results

Test period: 2017-10-02 to 2017-12-31 (91 days, 500 store-item series, 45,500 rows).

| Method | MAE (units) | WAPE % | Bias % |
|---|---|---|---|
| Repeat last week | 11.76 | 21.56 | +12.17 |
| 4-week average by weekday | 10.78 | 19.76 | +13.33 |
| Same day last year | 8.34 | 15.30 | -4.15 |
| **Gradient boosting** | **5.93** | **10.87** | **-0.50** |

WAPE by month (lower is better):

| Month | Same day last year | Gradient boosting |
|---|---|---|
| October | 14.9% | 10.6% |
| November | 14.6% | 10.2% |
| December | 16.8% | 12.1% |

**How to read the metrics.** MAE is the average miss in units. WAPE is total absolute error divided by total sales, so it is a percentage that is not distorted by slow-selling items. Bias keeps the sign: positive means the forecast is too high (overstock), negative means too low (stock-outs).

## Data

Kaggle [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only/data): daily unit sales for 10 stores and 50 items from 2013-01-01 to 2017-12-31 (913,000 rows, 500 series, no missing values). The data is not included in this repo. To reproduce, download `train.csv` from Kaggle into `data/raw/`.

## Approach

1. **Explore** (`01_eda.ipynb`): total sales grew about 35% from 2013 to 2017, with a strong yearly cycle (peak around July, low in January) and a strong weekday pattern (Sunday sells about 50% more than Monday).
2. **Baselines** (`02_baselines.ipynb`): three simple rules a store manager could apply by hand, to set the score a model has to beat.
3. **Model** (`03_model.ipynb`): one gradient boosting model (scikit-learn `HistGradientBoostingRegressor`) trained across all 500 series, with an absolute-error loss to match the metrics.

**Avoiding leakage.** The forecast is made once, on 1 October 2017, for the next 91 days. So every feature is built from data at least 91 days old at the target date: calendar features, sales one and two years earlier, a 7-day average around the same date last year, the recent 28-day level, and year-on-year growth. Short lags such as "sales 7 days ago" were deliberately left out, because a real planner forecasting 13 weeks ahead would not have them. The notebook includes a hand check of two features, and a leak test that hides all test-period sales, rebuilds the features and confirms the test rows are unchanged.

**Honest evaluation.** The split is by time, never random. The number of trees was chosen on a separate validation period (July to September 2017), and the test period was scored once at the end.

## Repo structure

```
notebooks/
  01_eda.ipynb          explore trend, seasonality, weekday pattern
  02_baselines.ipynb    three baseline forecasts and scoring
  03_model.ipynb        features, model, results, error breakdown
reports/                results tables (CSV)
images/                 charts used in this README
data/raw/               put train.csv here (not tracked)
```

## How to run

```bash
git clone https://github.com/kdhrmwn/demand-forecasting.git
cd demand-forecasting
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
mkdir -p data/raw
# download train.csv from Kaggle into data/raw/, then run notebooks 01, 02, 03 in order
jupyter notebook
```

## What went wrong and what I learned

- **My first feature plan would have leaked.** I originally planned short lag features such as sales 7 and 28 days ago. For a forecast made 13 weeks in advance, those use data from inside the test period, which would have produced scores that look good and mean nothing. I rebuilt every feature to be at least 91 days old and added a check that fails if any feature breaks the rule.
- **A single noisy day is a weak feature.** Last year's sales on the same day (`lag_364`) turned out much less useful than a 7-day average around that date. Smoothing helped more than adding more data.
- **The total looks better than the parts.** Forecast and actual total sales almost overlap on the chart, but per store-item per day the error is still about 11% (WAPE). Errors cancel out when added up, so I report the per-series metric.
- **A tooling detail:** LightGBM would not load on my Mac without a system library, so I used scikit-learn's gradient boosting, which is the same type of model, and picked the number of trees myself because its built-in early stopping uses a random split that is wrong for time series.

## Limitations

- **One test period.** The result is for Q4 2017 only, and December contains an unusual drop. Other quarters may give a different gap.
- **No external information.** The data has no holidays, prices, promotions or weather, so the model cannot explain the December drop. It can only learn that it repeats every year.
- **Single-number forecasts.** There is no uncertainty range.
- **Conservative features.** The same 91-day gap is used for all test days, even early ones where fresher data would have been available.
- **Limited tuning.** The best number of trees was at the upper limit I tried (800), and I did not search other settings widely.

## Next steps

- Evaluate on several quarters (rolling origin).
- Add prediction intervals.
- Compare against Prophet or SARIMA.
- Test more trees and other settings, using the validation period only.
- Move the feature code into `src/` with a script that reproduces the results.

---
*Keisha Dharmawan · [LinkedIn](https://www.linkedin.com/in/keisha-dharmawan-232a9042a)*
