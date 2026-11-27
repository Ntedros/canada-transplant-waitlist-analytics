# Canadian Organ Transplant Wait-List Analytics

An end-to-end data project on Canada's organ transplants and wait-lists: an **ETL pipeline** that cleans CIHI's published Excel tables, **SQL** for analysis, **machine learning** to group provinces, and **time-series forecasting** on 37 years of national data, backtested against real outcomes.

**Headline finding:** in 2022, Manitoba had **3.5 people waiting for every transplant performed**, the highest pressure of any province and almost 3 times the national rate (1.3).

![Wait-list pressure by province](chart_waitlist_pressure.png)

## Key findings (2022)

| | Manitoba | Canada |
|---|---|---|
| Transplants performed | 67 | 2,936 |
| Patients waiting on Dec 31 | 235 | 3,777 |
| **Waiting per transplant** | **3.5** | 1.3 |
| Deaths while waiting | 20 | 270 |
| Deaths per 100 waiting | 8.5 | 7.1 |
| Share of transplants from living donors | 43% | 20% |

1. **Manitoba stands out on wait-list pressure.** Saskatchewan (2.4) and Nova Scotia (1.9) are next. Alberta is lowest at 1.0.
2. **Manitoba leans heavily on living donors.** 43% of its transplants came from living donors, more than double the national share.
3. **Manitoba's deceased donors fell sharply:** from 22 in 2018 to 7 in 2021, then 13 in 2022. Nationally, donor numbers were roughly flat.
4. **Deaths on the wait-list are highest relative to list size in Ontario** (11.0 per 100 waiting) and Alberta (9.1).

![Deceased donors over time](chart_donor_trend.png)

## Machine learning

### Clustering provinces (unsupervised)
k-means groups the 7 provinces with transplant programs by five standardized features: waiting per transplant, deaths per 100 waiting, living donor share, share of deceased-donor transplants after circulatory death (DCD), and share of the wait-list on hold. The number of groups is picked by **silhouette score**.

**Result:** the best split (k=2, silhouette 0.33) puts **Manitoba in a group of its own**, with the other six provinces together. Manitoba is unusual on several measures at once, not just one.

![Province clusters](chart_province_clusters.png)

### Donor trend projection (regression)
A linear trend is fitted to each province's deceased donors for 2018 to 2022, with a 2023 projection and an 80% prediction interval (`donor_forecast.csv`). Manitoba's trend is down about 3 donors a year (R² 0.55). Most provinces have weak trends (low R²), which is itself a finding: year-to-year swings are large compared with any steady change.

## National trends and forecast, 1988 to 2027

Using CIHI's historical volumes file (1981 to 2024), this part looks at the long view and forecasts the next three years.

![National forecast](chart_national_forecast.png)

**What 37 years of data show**
- Transplants grew about **2.6 times**, from 1,199 in 1988 to 3,115 in 2024.
- **Deceased donors overtook living donors around 2014** and have driven most of the growth since.
- **Living donors have been flat** at roughly 550 to 600 a year since the mid-2000s.
- COVID cut transplants by about 15% in 2020 (3,059 to 2,613). They recovered by 2023.

**How the forecast was built**

Four models compete on every series:

| Model | Idea |
|---|---|
| `naive` | Next year equals this year: the baseline to beat |
| `drift` | Straight line from the first year to the last |
| `holt` | Holt's exponential smoothing with a damped trend (statsmodels) |
| `ridge_lags` | Ridge regression on the last 3 years plus a time index (scikit-learn) |

Each model is scored with a **rolling-origin backtest**: for every year from 2010 to 2024, it trains only on earlier years and predicts that year, just as it would have in real life.

| Series | Best model | Average miss (MAPE) | Naive baseline |
|---|---|---|---|
| Transplants | Holt | 5.8% | 6.4% |
| Deceased donors | Drift | 6.8% | 7.5% |
| Living donors | Holt | 5.5% | 6.7% |

**2025 to 2027 forecast (80% range)**

| Year | Transplants | Deceased donors | Living donors |
|---|---|---|---|
| 2025 | 3,192 (2,966 to 3,417) | 915 (834 to 996) | 590 (544 to 637) |
| 2026 | 3,242 (2,923 to 3,560) | 934 (819 to 1,049) | 593 (527 to 659) |
| 2027 | 3,291 (2,901 to 3,682) | 954 (813 to 1,094) | 595 (514 to 676) |

**The honest takeaway:** the best models beat the naive baseline by about 10 to 20%, not by a mile. Year-to-year swings of around 6% are normal, so the ranges matter as much as the point forecasts. The ranges come from each model's own backtest errors, so they reflect how wrong it has actually been.

### Honest limits
- The province data is **aggregate**: 7 provinces of treatment, one year of detail. The clustering describes patterns; it is not a prediction.
- National data from 2012 on includes Quebec figures that CIHI supplemented from hospital records, because of under-reporting.
- Counts are by **province of treatment**, so patients from provinces without transplant programs are counted where they are treated.
- Totals include pancreas islet cell transplants, as published by CIHI.
- CIHI notes that small cell sizes can make further analysis misleading.

## How it works

| Step | File | What it does |
|---|---|---|
| Extract and transform | `etl.py` | Finds each table inside CIHI's formatted sheets, cleans headers, turns "n/a" into missing values, and reshapes to tidy long format |
| Load | `etl.py` | Writes `tidy_counts.csv`, `donor_trend.csv` and a SQLite database (`transplants.db`) |
| Query | `queries.sql` | Example SQL: wait-list vs transplants, kidney demand, living donor share, donor change |
| Analyze | `analysis.py` | Computes province metrics (`province_metrics.csv`) and draws the charts |
| Model | `model.py` | k-means clustering with PCA view, and province donor trends with prediction intervals |
| Historical ETL | `etl_historical.py` | Loads the 1981 to 2024 national file, fills merged cells, reshapes to long format |
| Forecast | `forecast.py` | Backtests 4 models, picks the best per series, forecasts 2025 to 2027 with 80% ranges |
| Test | `test_pipeline.py` | 16 tests, including checks that totals add up, nothing is double counted, and the backtest never peeks at future data |

## Run it

```bash
pip install -r requirements.txt
python etl.py              # 2022 province tables -> tidy CSV + SQLite
python etl_historical.py   # 1981 to 2024 national tables -> tidy CSV + SQLite
python analysis.py         # province metrics + charts
python model.py            # clustering + province trends
python forecast.py         # backtest + national forecast
pytest                 # tests
sqlite3 transplants.db < queries.sql
```

## Next steps

- [x] Add 37 years of national data and a backtested forecast
- [ ] Check the 2025 forecast against CIHI's published 2025 figures
- [ ] Add CIHI's 2020, 2021, 2023, 2024 and 2025 province tables for a 6-year province panel: `etl.py` already takes a file path
- [ ] Add population data to compare rates per million people
- [ ] Interactive dashboard (Next.js or Power BI)

## Data source

Canadian Institute for Health Information:
- *Summary Statistics on Organ Transplants, Wait-Lists and Donors, 2022* (Canadian Organ Replacement Register, 2023), included as `cihi_corr_2022.xlsx`
- *Canadian Organ Donation and Transplantation Data System (CanODT) Historical ODT Volumes, 1981 to 2024*, included as `cihi_odt_historical_1981_2024.xlsx`

All analysis and any errors are my own.

## Tech

`Python` `pandas` `scikit-learn` `statsmodels` `SciPy` `SQL` `SQLite` `matplotlib` `ETL` `time-series forecasting` `pytest`
