"""Province-level metrics and charts.

Usage:
    python analysis.py        # needs tidy_counts.csv and donor_trend.csv from etl.py

Metrics (by province of treatment, 2022):
    transplants            all transplants performed
    waiting                patients on the wait-list on December 31
    waiting_per_transplant waiting / transplants: a simple "pressure" measure
    deaths_per_100_waiting deaths on the wait-list per 100 people waiting
    living_donor_share     share of transplants from living donors
    dcd_share_deceased     share of deceased-donor transplants after circulatory death (DCD)
    on_hold_share          share of the wait-list on hold (temporarily unable to receive a transplant)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).parent
TOTAL = "Overall total"
HIGHLIGHT = "Manitoba"


def province_metrics(counts: pd.DataFrame) -> pd.DataFrame:
    totals = counts[counts["organ_group"] == TOTAL]
    pivot = totals.pivot_table(
        index="region", columns=["table", "category"], values="count", aggfunc="sum"
    )

    def col(table, category):
        return pivot[(table, category)].astype(float)

    m = pd.DataFrame(index=pivot.index)
    m["transplants"] = col("transplants", "Total")
    m["waiting"] = col("waitlist", "Total")
    m["deaths_on_waitlist"] = col("waitlist_exits", "Deaths")
    m["waiting_per_transplant"] = m["waiting"] / m["transplants"]
    m["deaths_per_100_waiting"] = 100 * m["deaths_on_waitlist"] / m["waiting"]
    living = col("transplants", "LR") + col("transplants", "LUR")
    deceased = col("transplants", "NDD") + col("transplants", "DCD")
    m["living_donor_share"] = living / (living + deceased)
    m["dcd_share_deceased"] = col("transplants", "DCD") / deceased
    m["on_hold_share"] = col("waitlist", "On hold") / m["waiting"]
    return m.round(3)


def plot_pressure(metrics: pd.DataFrame, path: Path) -> None:
    data = metrics.drop(index="Canada", errors="ignore").sort_values(
        "waiting_per_transplant"
    )
    colors = ["#c0392b" if r == HIGHLIGHT else "#7f8c8d" for r in data.index]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.barh(data.index, data["waiting_per_transplant"], color=colors)
    if "Canada" in metrics.index:
        ax.axvline(
            metrics.loc["Canada", "waiting_per_transplant"],
            color="black",
            ls="--",
            lw=1,
        )
        ax.text(
            metrics.loc["Canada", "waiting_per_transplant"],
            -0.7,
            " Canada",
            va="bottom",
            fontsize=9,
        )
    ax.set_xlabel("People waiting on Dec 31 per transplant performed in 2022")
    ax.set_title("Wait-list pressure by province of treatment, 2022")
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_donor_trend(trend: pd.DataFrame, path: Path) -> None:
    deceased = trend.groupby(["region", "year"])["donors"].sum().unstack("region")
    base = deceased.loc[deceased.index.min()]
    indexed = 100 * deceased / base
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for region in indexed.columns:
        if region == "Canada":
            continue
        is_mb = region == HIGHLIGHT
        ax.plot(
            indexed.index,
            indexed[region],
            color="#c0392b" if is_mb else "#bdc3c7",
            lw=2.5 if is_mb else 1,
            label=region if is_mb else None,
            zorder=3 if is_mb else 1,
        )
    ax.plot(
        indexed.index, indexed["Canada"], color="black", ls="--", lw=1.5, label="Canada"
    )
    ax.axhline(100, color="#95a5a6", lw=0.8)
    ax.set_xticks(indexed.index)
    ax.set_ylabel(f"Deceased donors (index, {indexed.index.min()} = 100)")
    ax.set_title("Deceased organ donors over time, by province/region")
    ax.legend(frameon=False)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    counts = pd.read_csv(ROOT / "tidy_counts.csv")
    trend = pd.read_csv(ROOT / "donor_trend.csv")
    metrics = province_metrics(counts)
    metrics.to_csv(ROOT / "province_metrics.csv")
    plot_pressure(metrics, ROOT / "chart_waitlist_pressure.png")
    plot_donor_trend(trend, ROOT / "chart_donor_trend.png")
    pd.set_option("display.width", 140)
    print(metrics.sort_values("waiting_per_transplant", ascending=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
