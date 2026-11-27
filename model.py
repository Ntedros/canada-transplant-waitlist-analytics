"""Machine learning on the province metrics.

Usage:
    python model.py           # needs province_metrics.csv and donor_trend.csv

1. Clustering (unsupervised learning)
   Groups the 7 provinces with transplant programs by their wait-list profile,
   using k-means on standardized features. The number of groups (k) is chosen
   by silhouette score, which measures how well-separated the groups are.

2. Trend forecast (supervised regression)
   Fits a linear trend to each province's deceased donors for 2018 to 2022 and
   projects 2023 with an 80% prediction interval.

Honest limits: there are only 7 provinces and 5 years. These models describe
patterns; they are not reliable predictions. CIHI also warns that small counts
can make extra analysis misleading. Adding more years of CIHI data (see README)
is the best way to make this stronger.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent
FEATURES = [
    "waiting_per_transplant",
    "deaths_per_100_waiting",
    "living_donor_share",
    "dcd_share_deceased",
    "on_hold_share",
]
SEED = 42


def cluster_provinces(
    metrics: pd.DataFrame, k_options=(2, 3, 4)
) -> tuple[pd.DataFrame, dict]:
    data = metrics.drop(index="Canada", errors="ignore")[FEATURES]
    X = StandardScaler().fit_transform(data)
    scores = {}
    for k in k_options:
        labels = KMeans(n_clusters=k, n_init=20, random_state=SEED).fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    best_k = max(scores, key=scores.get)
    model = KMeans(n_clusters=best_k, n_init=20, random_state=SEED).fit(X)
    pca = PCA(n_components=2, random_state=SEED).fit(X)
    coords = pca.transform(X)
    out = data.copy()
    out["cluster"] = model.labels_
    out["pc1"], out["pc2"] = coords[:, 0], coords[:, 1]
    info = {
        "k": best_k,
        "silhouette": {k: round(v, 3) for k, v in scores.items()},
        "pca_variance_explained": round(float(pca.explained_variance_ratio_.sum()), 3),
    }
    return out, info


def forecast_trend(
    trend: pd.DataFrame, target_year: int = 2023, level: float = 0.80
) -> pd.DataFrame:
    deceased = trend.groupby(["region", "year"])["donors"].sum().reset_index()
    rows = []
    for region, g in deceased.groupby("region"):
        x, y = g["year"].to_numpy(float), g["donors"].to_numpy(float)
        n = len(x)
        fit = stats.linregress(x, y)
        pred = fit.intercept + fit.slope * target_year
        resid = y - (fit.intercept + fit.slope * x)
        s = np.sqrt(np.sum(resid**2) / (n - 2))
        se = s * np.sqrt(
            1 + 1 / n + (target_year - x.mean()) ** 2 / np.sum((x - x.mean()) ** 2)
        )
        t = stats.t.ppf(0.5 + level / 2, df=n - 2)
        rows.append(
            {
                "region": region,
                "slope_per_year": round(fit.slope, 2),
                "r_squared": round(fit.rvalue**2, 3),
                f"forecast_{target_year}": round(pred, 1),
                "interval_low": round(max(pred - t * se, 0), 1),
                "interval_high": round(pred + t * se, 1),
            }
        )
    return pd.DataFrame(rows).set_index("region")


def plot_clusters(clusters: pd.DataFrame, info: dict, path: Path) -> None:
    # Manitoba's group is red to match the other charts; other groups get neutral colours.
    mb_cluster = (
        clusters.loc["Manitoba", "cluster"] if "Manitoba" in clusters.index else None
    )
    others = iter(["#7f8c8d", "#2980b9", "#27ae60"])
    colors = {
        c: ("#c0392b" if c == mb_cluster else next(others))
        for c in sorted(clusters["cluster"].unique())
    }
    fig, ax = plt.subplots(figsize=(7, 5))
    for region, row in clusters.iterrows():
        ax.scatter(
            row["pc1"],
            row["pc2"],
            s=140,
            color=colors[row["cluster"]],
            edgecolor="white",
            zorder=2,
        )
        ax.annotate(
            region,
            (row["pc1"], row["pc2"]),
            xytext=(7, 5),
            textcoords="offset points",
            fontsize=9,
        )
    ax.axhline(0, color="#ecf0f1", zorder=0)
    ax.axvline(0, color="#ecf0f1", zorder=0)
    ax.set_xlabel("Principal component 1")
    ax.set_ylabel("Principal component 2")
    ax.set_title(
        f"Provinces grouped by wait-list profile (k-means, k={info['k']})\n"
        f"2D view keeps {info['pca_variance_explained']:.0%} of the variation",
        fontsize=11,
    )
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    metrics = pd.read_csv(ROOT / "province_metrics.csv", index_col="region")
    trend = pd.read_csv(ROOT / "donor_trend.csv")

    clusters, info = cluster_provinces(metrics)
    clusters.to_csv(ROOT / "province_clusters.csv")
    plot_clusters(clusters, info, ROOT / "chart_province_clusters.png")
    print(f"Clustering: chose k={info['k']} (silhouette by k: {info['silhouette']})")
    for c, members in clusters.groupby("cluster"):
        means = members[FEATURES].mean().round(2).to_dict()
        print(f"  Group {c}: {', '.join(members.index)}\n    average {means}")

    forecast = forecast_trend(trend)
    forecast.to_csv(ROOT / "donor_forecast.csv")
    print("\nDeceased donor trend, 2018 to 2022, with 2023 projection (80% interval):")
    print(forecast.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
