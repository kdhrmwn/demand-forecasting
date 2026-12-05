# Demand Forecasting: 13-Week Store-Item Sales

**How many units will each store-item sell over the next 13 weeks, so stock and staffing can be planned?**

![Forecast vs actual](images/model_vs_actual.png)

## Key findings

1. **The model cuts forecast error by 29% against the best simple rule.** On a held-out final quarter (Oct to Dec 2017), WAPE fell from 15.30% ("same day last year") to **10.87%**. The typical miss per store-item per day fell from 8.34 to 5.93 units.
2. **The result holds in every quarter.** Repeating the whole process for each quarter of 2017 gave a 28% to 29% reduction every time (average WAPE 10.52% vs 14.72%), and the model beat the baseline for all 500 store-items in all four quarters.
3. **It removes a systematic under-forecast.** The best baseline under-forecast by 4.15% (about 100,000 units over the quarter, a stock-out risk). The model's bias is -0.50% (about 12,400 units), and within 1% in every quarter.
4. **Forecasts come with a range.** An 80% prediction interval contains actual sales 77.5% of the time, with misses balanced above and below.
5. **Smoothing last year's pattern mattered most.** The most useful feature was a 7-day average around the same date last year, far ahead of a single day last year. Averaging removes day-to-day noise.
6. **December is the hardest month.** Sales drop suddenly at the start of December. Simple rules that copy recent weeks miss it completely. The model follows it, though December still has the highest error (12.1%).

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

Rolling-origin evaluation, one 13-week test period per quarter (`04_rolling_evaluation.ipynb`):

![WAPE by quarter](images/rolling_wape.png)

| Test quarter | Same day last year WAPE | Gradient boosting WAPE | Reduction |
|---|---|---|---|
| Q1 2017 | 16.35% | 11.74% | 28.2% |
| Q2 2017 | 13.61% | 9.75% | 28.3% |
| Q3 2017 | 13.61% | 9.71% | 28.7% |
| Q4 2017 | 15.30% | 10.87% | 29.0% |
| **Average** | **14.72%** | **10.52%** | **28.6%** |

Prediction intervals for Q4 2017 (`05_tuning_and_intervals.ipynb`): the 80% range (10th to 90th percentile) is about 18 units wide on average and contains actual sales 77.5% of the time (11.1% below, 11.3% above).

![Prediction interval](images/prediction_interval.png)

**How to read the metrics.** MAE is the average miss in units. WAPE is total absolute error divided by total sales, so it is a percentage that is not distorted by slow-selling items. Bias keeps the sign: positive means the forecast is too high (overstock), negative means too low (stock-outs).

## Data

Kaggle [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only/data): daily unit sales for 10 stores and 50 items from 2013-01-01 to 2017-12-31 (913,000 rows, 500 series, no missing values). The data is not included in this repo. To reproduce, download `train.csv` from Kaggle into `data/raw/`.

## Approach

1. **Explore** (`01_eda.ipynb`): total sales grew about 35% from 2013 to 2017, with a strong yearly cycle (peak around July, low in January) and a strong weekday pattern (Sunday sells about 50% more than Monday).
2. **Baselines** (`02_baselines.ipynb`): three simple rules a store manager could apply by hand, to set the score a model has to beat.
3. **Model** (`03_model.ipynb`): one gradient boosting model (scikit-learn `HistGradientBoostingRegressor`) trained across all 500 series, with an absolute-error loss to match the metrics.
4. **Rolling evaluation** (`04_rolling_evaluation.ipynb`): the same process repeated with four forecast origins, one per quarter of 2017, to check the result is not a one-off.
5. **Tuning and intervals** (`05_tuning_and_intervals.ipynb`): six settings with up to 2,000 trees, chosen on the validation period only, and 10th/90th percentile models for an 80% prediction interval.

**Avoiding leakage.** The forecast is made once, on 1 October 2017, for the next 91 days. So every feature is built from data at least 91 days old at the target date: calendar features, sales one and two years earlier, a 7-day average around the same date last year, the recent 28-day level, and year-on-year growth. Short lags such as "sales 7 days ago" were deliberately left out, because a real planner forecasting 13 weeks ahead would not have them. The notebook includes a hand check of two features, and a leak test that hides all test-period sales, rebuilds the features and confirms the test rows are unchanged. Notebook 04 runs the same leak test for every forecast origin.

**Honest evaluation.** The split is by time, never random. The number of trees was chosen on a separate validation period (July to September 2017), and the test period was scored once at the end.

## Repo structure

```
notebooks/
  01_eda.ipynb          explore trend, seasonality, weekday pattern
  02_baselines.ipynb    three baseline forecasts and scoring
  03_model.ipynb        features, model, results, error breakdown
  04_rolling_evaluation.ipynb   the same test repeated for each quarter of 2017
  05_tuning_and_intervals.ipynb tuning search and 80% prediction intervals
src/
  features.py           feature building and leak check
  model.py              time-based splits, choosing trees, training
  evaluate.py           MAE, WAPE and bias
run.py                  reproduces the main result in one command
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
# download train.csv from Kaggle into data/raw/, then either:
python run.py          # reproduces the main result (about 2 minutes)
jupyter notebook       # or run notebooks 01 to 05 in order
```

## What went wrong and what I learned

- **My first feature plan would have leaked.** I originally planned short lag features such as sales 7 and 28 days ago. For a forecast made 13 weeks in advance, those use data from inside the test period, which would have produced scores that look good and mean nothing. I rebuilt every feature to be at least 91 days old and added a check that fails if any feature breaks the rule.
- **A single noisy day is a weak feature.** Last year's sales on the same day (`lag_364`) turned out much less useful than a 7-day average around that date. Smoothing helped more than adding more data.
- **The total looks better than the parts.** Forecast and actual total sales almost overlap on the chart, but per store-item per day the error is still about 11% (WAPE). Errors cancel out when added up, so I report the per-series metric.
- **My first rolling leak check was too strict.** For the Q1 origin it also compared rows months after the test window, which are allowed to use later data, so it failed even though the model was fine. Limiting the check to the 13-week test window fixed it. A check is only useful if it tests the exact rule.
- **Tuning barely mattered.** Six settings scored within 0.05 units of each other on validation, and the best one improved test WAPE only from 10.87% to 10.82%. I kept the simpler model. Better information (holidays, promotions) would help more than more tuning.
- **A tooling detail:** LightGBM would not load on my Mac without a system library, so I used scikit-learn's gradient boosting, which is the same type of model, and picked the number of trees myself because its built-in early stopping uses a random split that is wrong for time series.

## Limitations

- **One year of test periods.** The four test quarters are all in 2017, because the features need two years of history.
- **No external information.** The data has no holidays, prices, promotions or weather, so the model cannot explain the December drop. It can only learn that it repeats every year.
- **Intervals slightly narrow.** The 80% interval covers 77.5% of actual sales, so it is a little overconfident, and it was checked on Q4 2017 only.
- **Conservative features.** The same 91-day gap is used for all test days, even early ones where fresher data would have been available.
- **Small tuning search.** Only six settings were tried, and the best was still at the 2,000-tree limit.
- **Very regular data.** The dataset looks simulated, so real retail data would probably be harder to forecast.

## Next steps

- Calibrate the prediction interval on the validation period so coverage reaches 80%.
- Add direct models for shorter horizons, so the first weeks of the quarter can use fresher data.
- Compare against a classical model such as Prophet or SARIMA.
- Try the same approach on real retail data with holidays and promotions.

---
*Keisha Dharmawan · [LinkedIn](https://www.linkedin.com/in/keisha-dharmawan-232a9042a)*
