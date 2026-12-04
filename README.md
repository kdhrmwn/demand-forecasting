# Demand Forecasting: 13-Week Store-Item Sales

**How many units will each store-item sell over the next 13 weeks, so stock and staffing can be planned?**

## Key findings
<!-- fill in after step 4, with real numbers -->
1. [Does your model beat the baselines? by how much?]
2. [Which stores/items are hardest to forecast?]

## Data
Kaggle [Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only/data): 5 years of daily sales, 10 stores, 50 items. Download `train.csv` into `data/raw/`.

## Approach
Time-based split (last 13 weeks of 2017 held out). Baselines: same-as-last-week, 4-week same-weekday average. Model: LightGBM with lag and rolling features. Metrics: MAE, WAPE.

## How to run
```bash
pip install -r requirements.txt
jupyter notebook
```

## What went wrong and what I learned
- [fill in as you go]

## Limitations
- Only date, store, item and sales: no prices, promotions or holidays.

## Next steps
- [fill in]
