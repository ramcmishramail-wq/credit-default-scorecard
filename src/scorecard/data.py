"""Load, check, clean and split the UCI credit card default data."""

from __future__ import annotations

import gzip
import hashlib
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_PATH = Path("data/uci_credit_default.csv.gz")
# SHA-256 of the uncompressed CSV, so a silently edited file is caught.
CSV_SHA256 = "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1"

TARGET = "default"
MONTHS = range(1, 7)  # 1 = September 2005 (latest) ... 6 = April 2005
STATUS = [f"status_{m}" for m in MONTHS]
BILL = [f"bill_{m}" for m in MONTHS]
PAID = [f"paid_{m}" for m in MONTHS]
ACCOUNT_COLUMNS = ["limit", *STATUS, *BILL, *PAID]
DEMOGRAPHIC_COLUMNS = ["sex", "education", "marriage", "age"]

# The source calls the latest repayment status PAY_0 and the next one PAY_2.
_RENAME = {
    "ID": "id",
    "LIMIT_BAL": "limit",
    "SEX": "sex",
    "EDUCATION": "education",
    "MARRIAGE": "marriage",
    "AGE": "age",
    "PAY_0": "status_1",
    **{f"PAY_{m}": f"status_{m}" for m in range(2, 7)},
    **{f"BILL_AMT{m}": f"bill_{m}" for m in MONTHS},
    **{f"PAY_AMT{m}": f"paid_{m}" for m in MONTHS},
    "default.payment.next.month": TARGET,
}


def validate_accounts(df: pd.DataFrame) -> None:
    """Raise ``ValueError`` when account columns are missing or hold impossible values."""
    missing = [c for c in ACCOUNT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")
    values = df[ACCOUNT_COLUMNS]
    wrong_type = [c for c in values if not pd.api.types.is_numeric_dtype(values[c])]
    if wrong_type:
        raise ValueError(f"columns must be numeric: {', '.join(wrong_type)}")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("account columns must not contain missing or infinite values")
    if (df["limit"] <= 0).any():
        raise ValueError("limit must be positive")
    if not df[STATUS].isin(range(-2, 10)).all().all():
        raise ValueError("repayment status must be a whole number from -2 to 9")
    if (df[PAID] < 0).any().any():
        raise ValueError("payments must not be negative")


def load_raw(path: Path | str = DEFAULT_PATH, verify: bool = True) -> pd.DataFrame:
    """Read the bundled CSV with readable column names, checking its hash first."""
    payload = gzip.decompress(Path(path).read_bytes())
    if verify and hashlib.sha256(payload).hexdigest() != CSV_SHA256:
        raise ValueError(f"{path} does not match the expected checksum")
    df = pd.read_csv(BytesIO(payload)).rename(columns=_RENAME)
    validate_accounts(df)
    return df


def read_accounts(path: Path | str) -> pd.DataFrame:
    """Read accounts to score, with either this project's column names or UCI's."""
    df = pd.read_csv(path).rename(columns=_RENAME)
    validate_accounts(df)
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated clients and fold undocumented category codes into "other"."""
    df = df.drop_duplicates(subset=[c for c in df.columns if c != "id"]).copy()
    # Codes 0, 5 and 6 of education and 0 of marriage are not in the data dictionary.
    df["education"] = df["education"].where(df["education"].isin([1, 2, 3]), 4)
    df["marriage"] = df["marriage"].where(df["marriage"].isin([1, 2]), 3)
    return df.reset_index(drop=True)


@dataclass(frozen=True)
class Split:
    """Disjoint samples: fit on train, choose on valid, report on test."""

    train: pd.DataFrame
    valid: pd.DataFrame
    test: pd.DataFrame


def split(df: pd.DataFrame, seed: int = 20050930, valid: float = 0.2, test: float = 0.2) -> Split:
    """Stratified random split. The data has one snapshot date, so no split by time exists."""
    if not (valid > 0 and test > 0 and valid + test < 1):
        raise ValueError("valid and test must be positive and sum to less than 1")
    rng = np.random.default_rng(seed)
    part = np.empty(len(df), dtype=int)
    for label in np.unique(df[TARGET]):
        rows = rng.permutation(np.flatnonzero(df[TARGET].to_numpy() == label))
        n_test, n_valid = round(len(rows) * test), round(len(rows) * valid)
        part[rows[:n_test]] = 2
        part[rows[n_test : n_test + n_valid]] = 1
        part[rows[n_test + n_valid :]] = 0
    return Split(*(df[part == k].reset_index(drop=True) for k in range(3)))
