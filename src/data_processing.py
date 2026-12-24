from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SURVEY = ROOT / "datasets/original/survey.xlsx"
FORMATS = ["csv", "xlsx", "xls"]


def check(name, data, limit=50):
    ext = Path(name).suffix.lower()[1:]
    if ext not in FORMATS or not 0 < len(data) <= limit * 1024**2:
        raise ValueError("Choose a nonempty CSV or Excel file within the upload limit.")
    if ext == "xlsx":
        with ZipFile(BytesIO(data)) as z:
            if sum(f.file_size for f in z.infolist()) > 250 * 1024**2 or any(
                f.lower().endswith("vbaproject.bin") for f in z.namelist()
            ):
                raise ValueError("Workbook too large or contains macros.")
    elif ext == "xls" and not data.startswith(b"\xd0\xcf\x11\xe0"):
        raise ValueError("Invalid XLS file.")
    elif ext == "csv" and b"\0" in data[:4096]:
        raise ValueError("Use a UTF-8 CSV.")
    return ext


def sheets(name, data, limit=50):
    ext = check(name, data, limit)
    if ext == "csv":
        return []
    with pd.ExcelFile(
        BytesIO(data), engine="openpyxl" if ext == "xlsx" else "xlrd"
    ) as book:
        return book.sheet_names


def read(name, data, sheet=0, sep=",", limit=50):
    ext = check(name, data, limit)
    opts = dict(keep_default_na=False, na_values=[""])
    if ext == "csv":
        d = pd.read_csv(
            BytesIO(data), sep=sep, encoding="utf-8-sig", low_memory=False, **opts
        )
    else:
        d = pd.read_excel(
            BytesIO(data),
            sheet_name=sheet,
            engine="openpyxl" if ext == "xlsx" else "xlrd",
            **opts,
        )
    if d.empty or d.size > 12000000 or len(d.columns) > 500:
        raise ValueError(
            "Expected 1–500 columns, at least one row and at most 12 million cells."
        )
    d.columns = d.columns.map(str)
    if not d.columns.is_unique:
        raise ValueError("Provide unique column names.")
    for c in d:
        s = d[c]
        if s.dtype == "object":
            d[c] = s.astype("string")
        if kind(d[c]) == "Numeric":
            d[c] = s.replace([np.inf, -np.inf], np.nan)
        elif (
            kind(d[c]) == "Text"
            and s.dropna().astype(str).str.fullmatch(r"\d{4}-\d\d-\d\d([T ].*)?").all()
            and s.notna().any()
        ):
            t = pd.to_datetime(s, errors="coerce", format="ISO8601", utc=True)
            if t.count() == s.count():
                d[c] = t.dt.tz_localize(None)
    d.index.name = "Source row"
    return d


def kind(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return "Datetime"
    if pd.api.types.is_bool_dtype(s):
        return "Boolean"
    if pd.api.types.is_numeric_dtype(s):
        return "Numeric"
    return "Text"


def columns(d, k="Numeric"):
    return [c for c in d if kind(d[c]) == k]


def filter_rows(d, filters):
    for c, (mode, value) in filters.items():
        s = d[c]
        if mode == "range":
            mask = s.between(*value)
        elif mode == "contains":
            mask = s.astype("string").str.contains(value, case=False, regex=False)
        elif mode == "missing":
            mask = s.isna()
        else:
            mask = s.isin(value)
        d = d.loc[mask.fillna(False)]
    return d
