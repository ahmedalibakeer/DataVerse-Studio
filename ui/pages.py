from uuid import uuid4

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analysis import aggregate, detail, frequency, outliers
from src.data_processing import columns, filter_rows, kind
from src.export import csv, excel
from src.pipeline import CLEAN, NUM, PREP, document, step
from src.visualization import CHARTS, PALETTES, recommend, style

from .components import (
    S,
    changed,
    confirm,
    controls,
    findings,
    navigate,
    plot,
    render,
    score,
    table,
)


def explorer():
    d = S.w.current.data
    mode = st.radio(
        "View",
        ["Records", "Schema", "Statistics", "Column intelligence"],
        index=3 if S.focus else 0,
        horizontal=True,
        label_visibility="collapsed",
    )
    if mode == "Schema":
        types = S.w.current.stats["dna"].drop(columns="Distribution").copy()
        types.insert(0, "Storage", d.dtypes.astype(str))
        table(types, len(types))
    elif mode == "Statistics":
        table(d.describe(include="all").T, len(d.columns))
    elif mode == "Column intelligence":
        column_panel(d)
    else:
        fields = st.multiselect("Visible fields", d.columns, placeholder="All fields")
        filters = {}
        with st.expander("Filter and sort", expanded=False):
            for c in st.multiselect("Filter fields", d.columns):
                a = d[c].dropna()
                if st.checkbox("Missing only · " + c):
                    filters[c] = ("missing", None)
                elif kind(a) == "Numeric" and len(a):
                    l, r = st.columns(2)
                    filters[c] = (
                        "range",
                        [
                            l.number_input(c + " minimum", value=float(a.min())),
                            r.number_input(c + " maximum", value=float(a.max())),
                        ],
                    )
                elif kind(a) == "Datetime" and len(a):
                    dates = st.date_input(c, (a.min().date(), a.max().date()))
                    if len(dates) == 2:
                        filters[c] = (
                            "range",
                            [
                                pd.Timestamp(dates[0]),
                                pd.Timestamp(dates[1])
                                + pd.Timedelta(days=1)
                                - pd.Timedelta(nanoseconds=1),
                            ],
                        )
                elif a.nunique() < 500:
                    vals = st.multiselect(c, a.unique())
                    if vals:
                        filters[c] = ("in", vals)
                else:
                    filters[c] = ("contains", st.text_input(c + " contains"))
            sort = st.selectbox("Order by", [None, *d.columns])
            desc = st.checkbox("Descending")
        view = filter_rows(d, filters)
        if sort:
            view = view.sort_values(sort, ascending=not desc)
        if fields:
            view = view[fields]
        part = st.radio(
            f"{len(view):,} matching records",
            ["First rows", "Last rows", "Page"],
            horizontal=True,
        )
        offset = 0
        if part == "Page":
            offset = (
                st.number_input("Page number", 1, max(1, (len(view) - 1) // S.rows + 1))
                - 1
            ) * S.rows
        table(view.tail(S.rows) if part == "Last rows" else view.iloc[offset:])
        st.download_button(
            "Download filtered CSV",
            csv(view),
            "filtered.csv",
            "text/csv",
            on_click="ignore",
        )


def column_panel(d):
    c = st.selectbox(
        "Inspect column",
        d.columns,
        index=list(d).index(S.focus[0]) if S.focus and S.focus[0] in d else 0,
    )
    s = d[c]
    l, r = st.columns([1, 2])
    with l:
        table(pd.Series(detail(s), name=c), 30)
    with r:
        if s.count() == 0:
            st.info("No observed values.")
            return
        if kind(s) == "Numeric":
            render(dict(x=c, type="Histogram", height=260), "hist")
            render(dict(x=c, type="Box", height=210), "box")
            with st.expander("Review rows outside IQR fences"):
                table(d[outliers(s)])
        elif kind(s) == "Datetime":
            time = s.dt.floor("D").value_counts().sort_index()
            plot(
                style(
                    px.line(
                        x=time.index,
                        y=time.values,
                        labels={"x": "Day", "y": "Frequency"},
                    ),
                    S.dark,
                )
            )
        else:
            render(dict(type="Bar", x=c), "freq")
    if kind(s) != "Numeric":
        table(frequency(s))


def edit(prep=False):
    w = S.w
    d = w.current.data
    if not prep:
        with st.expander("Cleaning recommendations"):
            for i in findings():
                if i["page"] == "Cleaning Lab":
                    st.write(
                        " · ".join(i["columns"][:2])
                        + " — "
                        + i["evidence"]
                        + ". "
                        + i["action"]
                    )
        with st.expander("Inspect exact duplicates"):
            table(d[d.duplicated(keep=False)])
    op = st.selectbox(
        "Operation",
        PREP + CLEAN[1:6] if prep else CLEAN,
        index=0 if prep or not S.focus else 4,
    )
    choices = columns(d) if op in NUM else list(d)
    defaults = [c for c in S.focus if c in choices] or choices[:1]
    if op == "Remove duplicates" and st.checkbox(
        "Match all columns", not bool(S.focus)
    ):
        cols = list(d)
    else:
        cols = st.multiselect(
            "Selected columns", choices, defaults, key=f"cols{S.epoch}{op}"
        )
    params = (
        {"value": st.text_input("Constant value", "Unknown")}
        if op == "Fill constant"
        else {}
    )
    if op.startswith("Convert"):
        st.caption(
            "Unparseable entries become missing. Dates use UTC. Check identifiers before conversion."
        )
    if op == "One-hot encoding" and any(d[c].nunique() > 30 for c in cols):
        st.warning(
            "Many categories will create many new features. Review identifiers first."
        )
    if op == "One-hot encoding":
        st.caption("Maximum 100 levels per field. Missing values remain missing.")
    if op == "Label encoding":
        st.caption("Codes use sorted text order and do not imply rank.")
    if op == "Clip IQR":
        st.caption(
            "Clips values to 1.5 × IQR fences. Extreme observations may be valid."
        )
    if cols:
        try:
            spec = document([step(d, op, cols, params)])
            candidate = w.preview(spec)[0]
            st.subheader("Preview changes")
            st.write(
                f"{len(d):,} → {len(candidate.data):,} rows   ·   {d.shape[1]} → {candidate.data.shape[1]} columns   ·   Health {score(w.current):.2f} → {score(candidate):.2f}"
            )
            st.caption(
                f"Missing cells {w.current.stats['missing']:,} → {candidate.stats['missing']:,}"
            )
            table(
                candidate.data[[c for c in candidate.data if c in cols or c not in d]]
                if op != "Drop columns"
                else candidate.data,
                8,
            )
            with st.expander("Parameters and fitted values"):
                st.json(spec, expanded=2)
            if st.button("Confirm and apply", type="primary"):
                w.apply(spec)
                changed(op + " applied.")
        except (ValueError, TypeError, ArithmeticError):
            st.warning(
                "Cannot preview this selection. Check compatible types, non-empty columns, category limits and parameter values."
            )
    controls()


def eda():
    d = S.w.current.data
    nums = columns(d)
    st.caption(
        "Full-table statistics use observed values. Pairwise correlations exclude incomplete pairs."
    )
    view = st.radio(
        "Analysis",
        ["Summary", "Frequency", "Group by", "Relationships"],
        horizontal=True,
    )
    if view == "Summary":
        table(pd.DataFrame({c: detail(d[c]) for c in d}).T, len(d.columns))
    elif view == "Frequency":
        table(frequency(d[st.selectbox("Column", d.columns)]))
    elif view == "Group by":
        g = st.selectbox("Group by field", d.columns)
        v = st.selectbox("Measure", nums or list(d))
        ops = st.multiselect(
            "Aggregation",
            ["count", "mean", "median", "min", "max", "std", "sum"]
            if nums
            else ["count", "nunique"],
            ["count", "mean"] if nums else ["count"],
        )
        if ops:
            table(aggregate(d, g, v, ops))
    else:
        pair = st.multiselect(
            "Select fields",
            list(d),
            nums[:4] if len(nums) > 1 else list(d)[:2],
            max_selections=30,
        )
        if len(pair) < 2:
            st.info("Choose at least two fields.")
            return
        numeric = [c for c in pair if c in nums]
        if len(numeric) > 1:
            render(dict(type=CHARTS[-1], x=numeric[0], fields=numeric), "corr")
            render(dict(type="Scatter", x=numeric[0], y=numeric[1]), "association")
        elif numeric:
            render(
                dict(
                    type="Box", x=next(c for c in pair if c not in nums), y=numeric[0]
                ),
                "groups",
            )
        elif max(d[c].nunique() for c in pair[:2]) <= 100:
            table(pd.crosstab(d[pair[0]], d[pair[1]]))
        else:
            st.info("Choose lower-cardinality fields for a cross-tabulation.")


def save(cfg):
    key = uuid4().hex
    S.w.gallery[key] = cfg.copy()
    return key


def charts():
    d = S.w.current.data
    if (
        st.radio(
            "Chart studio",
            ["Builder", "Gallery"],
            index=int(S.pop("show_gallery", False)),
            horizontal=True,
            label_visibility="collapsed",
        )
        == "Gallery"
    ):
        gallery()
        return
    nums = columns(d)
    selected = st.multiselect(
        "Explore fields",
        d.columns,
        S.focus
        or [c for c in columns(d, "Text") if 2 <= d[c].nunique() <= 16][:1]
        or nums[:1]
        or list(d)[:1],
        max_selections=30,
    )
    if not selected:
        return
    tip, why, alts = recommend(d, selected)
    st.caption(f"Recommended · {tip} — {why} Also try " + ", ".join(alts) + ".")
    l, r = st.columns([1, 2.15])
    with l:
        typ = st.selectbox("Chart type", CHARTS, CHARTS.index(tip))
        numeric = [c for c in selected if c in nums]
        dim = [c for c in selected if c not in nums]
        cfg = {"type": typ, "x": selected[0]}
        if typ in ["Scatter", "Line", "Box", "Histogram", CHARTS[-1]] and not nums:
            st.info("Convert a measure to numeric in Cleaning Lab first.")
            return
        if typ == CHARTS[-1]:
            cfg["fields"] = st.multiselect(
                "Numeric fields",
                nums,
                numeric if len(numeric) >= 2 else nums[:10],
                max_selections=30,
            )
            if len(cfg["fields"]) < 2:
                st.info("Select at least two measures.")
                return
        else:
            xs = nums if typ in ["Histogram", "Scatter"] else list(d)
            x0 = next(
                (
                    c
                    for c in (
                        dim + selected
                        if typ in ["Bar", "Box", "Line", "Pie"]
                        else selected
                    )
                    if c in xs
                ),
                xs[0],
            )
            x = cfg["x"] = st.selectbox("X axis", xs, xs.index(x0))
            if typ != "Histogram":
                ys = (
                    [None]
                    if typ in ["Bar", "Pie"] or (typ == "Box" and x in nums)
                    else []
                ) + nums
                y0 = next((c for c in numeric if c != x), ys[0])
                cfg["y"] = st.selectbox(
                    "Y axis",
                    ys,
                    ys.index(y0),
                    format_func=lambda v: (
                        v or ("Single measure" if typ == "Box" else "Row count")
                    ),
                )
            if typ != "Pie":
                cfg["color"] = st.selectbox(
                    "Color group",
                    [None, *[c for c in d if d[c].nunique() <= 40 and c != x]],
                )
            if typ in ["Pie", "Bar"]:
                cfg["top"] = st.slider("Top categories", 1, 100, 12)
                if cfg["y"]:
                    cfg["agg"] = st.selectbox(
                        "Aggregation", ["mean", "median", "sum", "min", "max", "count"]
                    )
            if typ in ["Pie", "Bar", "Line"]:
                cfg["sort"] = st.selectbox(
                    "Sort", ["Ascending", "Descending"], index=int(typ != "Line")
                )
            if typ == "Histogram":
                cfg["bins"] = st.slider("Bins", 3, 100, 25)
        cfg["title"] = st.text_input(
            "Chart title", typ + " · " + cfg["x"] if typ != CHARTS[-1] else typ
        )
        with st.expander("Appearance"):
            if typ not in ["Pie", CHARTS[-1]]:
                cfg["xlabel"] = st.text_input("X label")
                cfg["ylabel"] = st.text_input("Y label")
            if typ != CHARTS[-1]:
                cfg["legend"] = st.checkbox("Show legend", True)
                cfg["palette"] = st.selectbox("Palette", PALETTES.keys())
            cfg["height"] = st.slider("Height", 280, 850, 420)
            cfg["width"] = st.slider("Width", 320, 1400, 900)
    with r:
        try:
            fig = render(cfg, "live")
        except (ValueError, KeyError, TypeError):
            st.warning(
                "Check the axes, categories and measure. Pies require positive totals."
            )
            return
        chart_actions(cfg, fig)


def chart_actions(cfg, fig, key=None):
    a, b, c = st.columns(3)
    if key is None and a.button("Save chart", type="primary", width="stretch"):
        save(cfg)
        st.toast("Saved to gallery.")
    if key and a.button("Duplicate", width="stretch"):
        save(dict(cfg, title=cfg["title"] + " copy"))
        st.rerun()
    if b.button("Add to report", width="stretch"):
        key = key or save(cfg)
        if key not in S.included:
            S.included.append(key)
        st.toast("Selected in Report Studio.")
    fig.update_layout(paper_bgcolor="#171e32" if S.dark else "#ffffff")
    c.download_button(
        "Chart HTML",
        fig.to_html(include_plotlyjs=True),
        "chart.html",
        "text/html",
        on_click="ignore",
        width="stretch",
    )
    st.caption("Use the camera in the chart toolbar to download a PNG.")


def gallery():
    g = S.w.gallery
    if not g:
        st.info("Save a chart in the builder to start your gallery.")
        return
    k = st.selectbox("Saved charts", list(g), format_func=lambda k: g[k]["title"])
    name = st.text_input("Chart name", g[k]["title"], key="name" + k)
    a, b = st.columns(2)
    if a.button("Rename", disabled=not name.strip()):
        g[k]["title"] = name
        st.rerun()
    if b.button("Delete chart"):
        S.delete_id = k
        confirm("delete")
    try:
        fig = render(g[k], "saved" + k)
    except (KeyError, ValueError, TypeError):
        st.warning(
            "This chart needs an earlier schema. Undo the relevant step or rebuild the chart."
        )
        return
    chart_actions(g[k], fig, k)


def export_center():
    d = S.w.current.data
    st.subheader("Working dataset")
    st.caption(
        "Text beginning with a spreadsheet formula character is prefixed with an apostrophe in CSV. Excel stores text literally."
    )
    a, b = st.columns(2)
    a.download_button(
        "Download CSV",
        csv(d),
        "working.csv",
        "text/csv",
        on_click="ignore",
        width="stretch",
        type="primary",
    )
    if len(d) < 1048576:
        if b.button("Prepare Excel workbook", width="stretch"):
            with st.spinner("Writing Excel…"):
                b.download_button(
                    "Download Excel",
                    excel(d),
                    "working.xlsx",
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    on_click="ignore",
                )
    else:
        b.info("Excel row limit reached. Use CSV.")
    st.download_button(
        "Download pipeline",
        S.w.export(),
        "pipeline.json",
        "application/json",
        on_click="ignore",
    )
    st.button("Build a report", on_click=navigate, args=("Report Studio",))
    if st.button("Export saved charts"):
        S.show_gallery = True
        navigate("Chart Studio")
        st.rerun()
