"""ETL for CIHI's historical volumes file (Canada, 1981 to 2024).

Usage:
    python etl_historical.py                          # reads cihi_odt_historical_1981_2024.xlsx
    python etl_historical.py path/to/file.xlsx

Outputs:
    historical_transplants.csv   age group x organ x donor type x year
    historical_donors.csv        donor type x year
    (both also loaded into transplants.db)

The sheet uses merged cells, so "Adult" and "Kidney" appear only on the first
row of each block. We fill those labels down, turn the dash used for "not
applicable" into missing values, and reshape to long format.
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import pandas as pd

from etl import clean_label, to_number

ROOT = Path(__file__).parent
DEFAULT_FILE = ROOT / "cihi_odt_historical_1981_2024.xlsx"
NOT_APPLICABLE = "—"  # em dash, CIHI's "not applicable" marker


def _table(xlsx: Path, sheet: str, first_header: str) -> pd.DataFrame:
    raw = pd.read_excel(xlsx, sheet_name=sheet, header=None, dtype=object)
    header_idx = next(i for i, v in raw[0].items() if clean_label(v) == first_header)
    header = [clean_label(h) for h in raw.iloc[header_idx]]
    body = raw.iloc[header_idx + 1 :].copy()
    body.columns = header
    # stop at the "Notes"/"Note" line
    labels = body.iloc[:, 0].map(lambda v: clean_label(v) if pd.notna(v) else "")
    stop = next((i for i, v in enumerate(labels) if v.startswith("Note")), len(body))
    body = body.iloc[:stop]
    body = body.loc[:, [c for c in body.columns if c and c != "nan"]]
    return body.reset_index(drop=True)


def _years(columns) -> list[str]:
    return [c for c in columns if c.isdigit()]


def _clean_value(v):
    return pd.NA if isinstance(v, str) and v.strip() == NOT_APPLICABLE else to_number(v)


def historical_transplants(xlsx: Path = DEFAULT_FILE) -> pd.DataFrame:
    df = _table(xlsx, "Table 1", "Age group")
    id_cols = ["Age group", "Organ", "Donor type"]
    df[["Age group", "Organ"]] = df[["Age group", "Organ"]].ffill()  # undo merged cells
    for c in id_cols:
        df[c] = df[c].map(clean_label)
    long = df.melt(
        id_vars=id_cols,
        value_vars=_years(df.columns),
        var_name="year",
        value_name="transplants",
    )
    long.columns = ["age_group", "organ", "donor_type", "year", "transplants"]
    long["year"] = long["year"].astype(int)
    long["transplants"] = long["transplants"].map(_clean_value).astype("Int64")
    return long


def historical_donors(xlsx: Path = DEFAULT_FILE) -> pd.DataFrame:
    df = _table(xlsx, "Table 2", "Type of donor")
    df["Type of donor"] = df["Type of donor"].map(clean_label)
    long = df.melt(
        id_vars=["Type of donor"],
        value_vars=_years(df.columns),
        var_name="year",
        value_name="donors",
    )
    long.columns = ["donor_type", "year", "donors"]
    long["year"] = long["year"].astype(int)
    long["donors"] = long["donors"].map(_clean_value).astype("Int64")
    return long


def national_series(transplants: pd.DataFrame, donors: pd.DataFrame) -> pd.DataFrame:
    """One row per year: total transplants (adult + pediatric) and donors by type."""
    tx = transplants[
        (transplants.organ == "Total") & (transplants.donor_type == "Total")
    ]
    tx = tx.groupby("year")["transplants"].sum(min_count=1).rename("transplants")
    dn = donors.pivot_table(
        index="year", columns="donor_type", values="donors", aggfunc="sum"
    )
    dn.columns = [f"{c.lower()}_donors" for c in dn.columns]
    return pd.concat([tx, dn], axis=1).sort_index()


def main(argv: list[str]) -> int:
    xlsx = Path(argv[1]) if len(argv) > 1 else DEFAULT_FILE
    tx, dn = historical_transplants(xlsx), historical_donors(xlsx)
    tx.to_csv(ROOT / "historical_transplants.csv", index=False)
    dn.to_csv(ROOT / "historical_donors.csv", index=False)
    with sqlite3.connect(ROOT / "transplants.db") as db:
        tx.to_sql("historical_transplants", db, if_exists="replace", index=False)
        dn.to_sql("historical_donors", db, if_exists="replace", index=False)
    print(f"Loaded {len(tx)} transplant rows and {len(dn)} donor rows from {xlsx.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
