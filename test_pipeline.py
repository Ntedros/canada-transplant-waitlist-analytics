"""Tests for the ETL, metrics and models. Run with: pytest"""

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from analysis import province_metrics
from etl import (
    DEFAULT_FILE,
    clean_label,
    read_table,
    tidy_counts,
    tidy_trend,
    to_number,
)
from etl_historical import historical_donors, historical_transplants, national_series
from forecast import MODELS, backtest, forecast, score
from model import cluster_provinces, forecast_trend

ROOT = Path(__file__).parent


@pytest.fixture(scope="module")
def counts():
    return tidy_counts(DEFAULT_FILE)


@pytest.fixture(scope="module")
def trend():
    return tidy_trend(DEFAULT_FILE)


def test_clean_label_fixes_line_breaks_and_nbsp():
    assert clean_label("Kidney\nsingle\nadult ") == "Kidney single adult"
    assert clean_label("Quebec\xa0\xa0") == "Quebec"


def test_to_number_handles_not_applicable():
    assert to_number("n/a") is pd.NA
    assert to_number(5) == 5


def test_read_table_stops_before_notes():
    df = read_table(DEFAULT_FILE, "Table 1A")
    assert df.columns[0] == "Province"
    assert not df.iloc[:, 0].str.startswith("Note").any()
    assert "Canada" in set(df.iloc[:, 0])


def test_province_rows_add_up_to_canada(counts):
    """The province rows should sum to CIHI's Canada row."""
    totals = counts[
        (counts.organ_group == "Overall total") & (counts.category == "Total")
    ]
    for table in ("transplants", "waitlist"):
        t = totals[totals.table == table]
        provinces = t[t.region != "Canada"]["count"].sum()
        canada = t[t.region == "Canada"]["count"].sum()
        assert provinces == canada, table


def test_overall_total_matches_sum_of_organ_columns(counts):
    """Guards against double counting: the 'Overall total' column must equal the sum of the others."""
    rows = counts[(counts.table == "waitlist") & (counts.category == "Total")]
    for region, g in rows.groupby("region"):
        parts = g[g.organ_group != "Overall total"]["count"].sum()
        total = g[g.organ_group == "Overall total"]["count"].sum()
        assert parts == total, region


def test_trend_has_five_years_per_region(trend):
    assert sorted(trend.year.unique()) == [2018, 2019, 2020, 2021, 2022]
    assert trend.groupby("region").year.nunique().eq(5).all()


def test_metrics_values(counts):
    m = province_metrics(counts)
    mb = m.loc["Manitoba"]
    assert mb.transplants == 67 and mb.waiting == 235
    assert mb.waiting_per_transplant == pytest.approx(235 / 67, abs=0.001)
    assert (m["living_donor_share"].between(0, 1)).all()


def test_clustering_is_reproducible(counts):
    m = province_metrics(counts)
    first, info = cluster_provinces(m)
    second, _ = cluster_provinces(m)
    assert (first.cluster == second.cluster).all()
    assert "Canada" not in first.index
    assert info["k"] in (2, 3, 4)


def test_forecast_interval_contains_forecast(trend):
    f = forecast_trend(trend)
    assert (f.interval_low <= f.forecast_2023).all() and (
        f.forecast_2023 <= f.interval_high
    ).all()


def test_sql_queries_run(tmp_path, counts, trend):
    db = tmp_path / "t.db"
    with sqlite3.connect(db) as con:
        counts.to_sql("counts", con, index=False)
        trend.to_sql("donor_trend", con, index=False)
        historical_transplants().to_sql("historical_transplants", con, index=False)
        sql = (ROOT / "queries.sql").read_text()
        statements = [s for s in sql.split(";") if "SELECT" in s]
        for s in statements:
            body = "\n".join(
                line for line in s.splitlines() if not line.startswith(".")
            )
            assert con.execute(body).fetchall()


# ---------------------------------------------------------- historical data


@pytest.fixture(scope="module")
def history():
    return national_series(historical_transplants(), historical_donors())


def test_historical_merged_cells_filled():
    tx = historical_transplants()
    assert tx.age_group.notna().all() and tx.organ.notna().all()
    assert set(tx.age_group) == {"Adult", "Pediatric"}


def test_historical_organ_rows_add_up_to_total():
    tx = historical_transplants()
    t = tx[(tx.year == 2024) & (tx.age_group == "Adult")]
    total = t[(t.organ == "Total") & (t.donor_type == "Total")].transplants.sum()
    by_organ = t[
        (t.organ != "Total")
        & ((t.donor_type == "Total") | ~t.organ.isin(["Kidney", "Liver", "Lung"]))
    ]
    assert by_organ.transplants.sum() == total


def test_donor_types_add_up(history):
    h = history.dropna()
    assert (h.living_donors + h.deceased_donors == h.total_donors).all()


def test_every_model_returns_the_right_horizon(history):
    y = history.transplants.dropna().astype(float)
    for name, model in MODELS.items():
        assert len(model(y, 3)) == 3, name


def test_backtest_only_uses_past_data(history):
    y = history.transplants.dropna().astype(float)
    bt = backtest(y, years=[2015])
    naive_pred = bt[bt.model == "naive"].pred.iloc[0]
    assert (
        naive_pred == y.loc[2014]
    )  # naive forecast for 2015 must equal the 2014 value


def test_forecast_ranges_widen_with_horizon(history):
    y = history.transplants.dropna().astype(float)
    bt = backtest(y)
    best = score(bt).index[0]
    f = forecast(y, bt, best)
    widths = (f.high - f.low).tolist()
    assert widths == sorted(widths) and (f.low <= f.forecast).all()
