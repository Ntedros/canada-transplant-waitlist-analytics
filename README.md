# Canadian Organ Transplant Wait-List Analytics

An end-to-end data project on Canada's organ transplant wait-lists: an **ETL pipeline** that cleans CIHI's published Excel tables, **SQL** for analysis, **machine learning** to group provinces and project donor trends, and charts that tell the story.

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

### Honest limits
- The data is **aggregate**: 7 provinces of treatment and 5 years. These models describe patterns; they are not reliable predictions.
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
| Model | `model.py` | k-means clustering with PCA view, and trend projection with prediction intervals |
| Test | `test_pipeline.py` | 10 tests, including checks that provinces add up to the Canada totals and that nothing is double counted |

## Run it

```bash
pip install -r requirements.txt
python etl.py          # Excel -> tidy CSV + SQLite
python analysis.py     # metrics + charts
python model.py        # clustering + trend projection
pytest                 # tests
sqlite3 transplants.db < queries.sql
```

## Next steps

- [ ] Add CIHI's earlier yearly tables (2013 to 2021) for a 10-year panel: `etl.py` already takes a file path, so each year loads the same way
- [ ] Add population data to compare rates per million people
- [ ] Interactive dashboard (Next.js or Power BI)

## Data source

Canadian Institute for Health Information. *Summary Statistics on Organ Transplants, Wait-Lists and Donors, 2022* (Canadian Organ Replacement Register, 2023). The original file is included as `cihi_corr_2022.xlsx`. All analysis and any errors are my own.

## Tech

`Python` `pandas` `scikit-learn` `SciPy` `SQL` `SQLite` `matplotlib` `ETL` `pytest`
