import numpy as np
import pandas as pd

from .data_processing import kind

DEFAULT = {
    "Completeness": 40,
    "Duplicate-free": 25,
    "Type consistency": 20,
    "Inside IQR fences": 15,
}


def fences(s):
    a, b = s.quantile([0.25, 0.75])
    return a - 1.5 * (b - a), b + 1.5 * (b - a)


def outliers(s):
    if s.count() < 4:
        return pd.Series(False, index=s.index)
    return s.notna() & ~s.between(*fences(s))


def frequency(s):
    counts = s.value_counts()
    return pd.DataFrame({"Count": counts, "Share %": 100 * counts / max(1, s.count())})


def detail(s):
    a = s.dropna()
    info = {
        "Type": kind(s),
        "Missing": s.isna().sum(),
        "Unique": a.nunique(),
        "Observed": len(a),
    }
    if a.empty:
        return info
    if kind(s) == "Numeric":
        info.update(
            {
                "Mean": a.mean(),
                "Median": a.median(),
                "Mode": a.mode().iloc[0],
                "Std dev": a.std(),
                "Minimum": a.min(),
                "Q1": a.quantile(0.25),
                "Q3": a.quantile(0.75),
                "Maximum": a.max(),
                "Potential outliers": outliers(a).sum(),
                "Skew": a.skew(),
            }
        )
    elif kind(s) == "Datetime":
        info.update({"Earliest": a.min(), "Latest": a.max(), "Span": a.max() - a.min()})
    else:
        info["Most frequent"] = a.value_counts().index[0]
    return info


def profile(d):
    rows = []
    for c, s in d.items():
        a = s.dropna()
        k = kind(s)
        n = len(a)
        u = a.nunique()
        target = None
        invalid = eligible = out = checked = 0
        skew = 0.0
        dominant = 0.0
        if k == "Numeric" and n:
            hist = np.histogram(a.astype(float), bins=10)[0]
            if n >= 4:
                checked = n
                out = int(outliers(a).sum())
            if n >= 3:
                skew = a.skew()
        elif k == "Datetime" and n:
            hist = np.histogram(a.astype("int64"), bins=10)[0]
        else:
            counts = a.value_counts()
            hist = counts.head(10).to_numpy()
            dominant = hist[0] / n if n else 0
            if k == "Text" and n:
                numeric = pd.to_numeric(a, errors="coerce").count()
                dates = 0
                if (
                    numeric / n < 0.8
                    and a.astype(str).str.contains(r"\d[./-]\d").mean() >= 0.8
                ):
                    dates = pd.to_datetime(
                        a, format="mixed", errors="coerce", utc=True
                    ).count()
                if max(numeric, dates) / n >= 0.8:
                    target = "Numeric" if numeric > dates else "Datetime"
                    eligible = n
                    invalid = n - max(numeric, dates)
        rows.append(
            dict(
                Column=c,
                Type=k,
                Missing=len(d) - n,
                MissingPct=100 * (len(d) - n) / len(d),
                Unique=u,
                Ratio=u / max(n, 1),
                Outliers=out,
                Checked=checked,
                Expected=target,
                Invalid=invalid,
                Eligible=eligible,
                Skew=skew,
                Dominance=dominant,
                Distribution=list(map(int, hist)),
            )
        )
    p = pd.DataFrame(rows).set_index("Column")
    return dict(
        dna=p,
        rows=len(d),
        cols=len(d.columns),
        missing=int(p.Missing.sum()),
        duplicates=int(d.duplicated().sum()),
        outliers=int(p.Outliers.sum()),
        memory=int(d.memory_usage(deep=True).sum()),
    )


def health(stats, weights=None):
    p = stats["dna"]
    w = weights if weights is not None else DEFAULT

    def rate(bad, total):
        return 100 * (1 - bad / total) if total else None

    scores = dict(
        zip(
            DEFAULT,
            [
                rate(stats["missing"], stats["rows"] * stats["cols"]),
                rate(stats["duplicates"], stats["rows"]),
                rate(p.Invalid.sum(), p.Eligible.sum()),
                rate(stats["outliers"], p.Checked.sum()),
            ],
        )
    )
    active = {k: w[k] for k, v in scores.items() if v is not None}
    if min(active.values()) < 0 or not sum(active.values()):
        raise ValueError("Give an applicable metric a positive weight.")
    return round(
        sum(scores[k] * v for k, v in active.items()) / sum(active.values()), 2
    ), scores


def compare(a, b):
    common = a.columns.intersection(b.columns)
    ids = a.index.intersection(b.index)
    return {
        "Added": list(b.columns.difference(a.columns)),
        "Removed": list(a.columns.difference(b.columns)),
        "Modified on shared rows": [
            c for c in common if not a.loc[ids, c].equals(b.loc[ids, c])
        ],
        "Type changes": [
            f"{c} ({a[c].dtype} → {b[c].dtype})"
            for c in common
            if a[c].dtype != b[c].dtype
        ],
    }


def aggregate(d, group, value, op):
    return d.groupby(group, dropna=False, observed=True)[value].agg(op)
