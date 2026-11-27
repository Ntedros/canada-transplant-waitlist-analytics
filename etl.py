"""Extract, transform, load: turn CIHI's Excel tables into tidy data.

Usage:
    python etl.py                      # reads cihi_corr_2022.xlsx
    python etl.py path/to/file.xlsx

Outputs:
    tidy_counts.csv     one row per province x table x category x organ group
    donor_trend.csv     deceased donors by province, donor type and year
    transplants.db      the same two tables in SQLite, ready for SQL queries

CIHI's sheets are built for people to read, not for code: title rows, notes,
line breaks inside headers, 'n/a' cells and stray non-breaking spaces. This
script finds each table's header row, keeps only the data rows, and reshapes
everything into long ("tidy") format.
"""

from __future__ import annotations

import re
import sqlite3
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
DEFAULT_FILE = ROOT / "cihi_corr_2022.xlsx"

# sheet name -> (short table name, label of its second column)
COUNT_TABLES = {
    "Table 1A": "transplants",
    "Table 2A": "waitlist",
    "Table 2C": "waitlist_exits",
}
TREND_TABLE = "Table 4"
FIRST_HEADERS = ("Province", "Province/region", "Donor source")


def clean_label(value) -> str:
    """'Kidney\\nsingle\\nadult ' -> 'Kidney single adult'; also strips non-breaking spaces."""
    return re.sub(r"\s+", " ", str(value).replace("\xa0", " ")).strip()


def read_table(xlsx: Path, sheet: str) -> pd.DataFrame:
    """Return the data rows of one CIHI sheet, with clean column names."""
    raw = pd.read_excel(xlsx, sheet_name=sheet, header=None, dtype=object)
    header_idx = next(i for i, v in raw[0].items() if clean_label(v) in FIRST_HEADERS)
    header = [clean_label(h) for h in raw.iloc[header_idx]]
    body = raw.iloc[header_idx + 1 :].copy()
    body.columns = header
    # data rows end at the first blank first cell or the "Notes" line
    first_col = body.iloc[:, 0].map(lambda v: clean_label(v) if pd.notna(v) else "")
    end = next(
        (i for i, v in enumerate(first_col) if v == "" or v.startswith("Note")),
        len(body),
    )
    body = body.iloc[:end]
    body = body.loc[:, [c for c in body.columns if c and c != "nan"]]
    body.iloc[:, 0] = body.iloc[:, 0].map(clean_label)
    body.iloc[:, 1] = body.iloc[:, 1].map(clean_label)
    return body.reset_index(drop=True)


def to_number(value):
    """'n/a' and blanks become missing values; everything else becomes a number."""
    if pd.isna(value) or str(value).strip().lower() in ("n/a", "", "-"):
        return pd.NA
    return pd.to_numeric(value)


def tidy_counts(xlsx: Path) -> pd.DataFrame:
    frames = []
    for sheet, name in COUNT_TABLES.items():
        df = read_table(xlsx, sheet)
        region_col, category_col = df.columns[:2]
        long = df.melt(
            id_vars=[region_col, category_col],
            var_name="organ_group",
            value_name="count",
        )
        long = long.rename(columns={region_col: "region", category_col: "category"})
        long["table"] = name
        long["count"] = long["count"].map(to_number).astype("Int64")
        frames.append(long)
    out = pd.concat(frames, ignore_index=True)
    out["year"] = 2022
    return out[["year", "table", "region", "category", "organ_group", "count"]]


def tidy_trend(xlsx: Path) -> pd.DataFrame:
    df = read_table(xlsx, TREND_TABLE)
    region_col, type_col = df.columns[:2]
    long = df.melt(id_vars=[region_col, type_col], var_name="year", value_name="donors")
    long = long.rename(columns={region_col: "region", type_col: "donor_type"})
    long["donor_type"] = long["donor_type"].str.replace(" procured", "", regex=False)
    long["year"] = long["year"].astype(int)
    long["donors"] = long["donors"].map(to_number).astype("Int64")
    return long[["region", "donor_type", "year", "donors"]]


def main(argv: list[str]) -> int:
    xlsx = Path(argv[1]) if len(argv) > 1 else DEFAULT_FILE
    counts, trend = tidy_counts(xlsx), tidy_trend(xlsx)
    counts.to_csv(ROOT / "tidy_counts.csv", index=False)
    trend.to_csv(ROOT / "donor_trend.csv", index=False)
    with sqlite3.connect(ROOT / "transplants.db") as db:
        counts.to_sql("counts", db, if_exists="replace", index=False)
        trend.to_sql("donor_trend", db, if_exists="replace", index=False)
    print(
        f"Loaded {len(counts)} count rows and {len(trend)} trend rows from {xlsx.name}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
