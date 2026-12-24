import os
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go

from .data_processing import columns, kind

# Kaleido uses the local Edge executable for static report and notebook images.
for folder in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
    if os.getenv(folder):
        edge = Path(os.environ[folder]) / "Microsoft/Edge/Application/msedge.exe"
        if edge.is_file():
            os.environ.setdefault("BROWSER_PATH", str(edge))
            break

PALETTES = {
    "Orbit": ["#9074fa", "#18bbd1", "#37c790", "#f3b852", "#f27296", "#608af6"],
    "Ocean": px.colors.qualitative.Safe,
    "Spectrum": px.colors.qualitative.Bold,
}
CHARTS = ["Histogram", "Bar", "Pie", "Box", "Scatter", "Line", "Correlation heatmap"]


def recommend(d, selected):
    kinds = [kind(d[c]) for c in selected]
    n = kinds.count("Numeric")
    if "Datetime" in kinds and n:
        return "Line", "Follow a numeric measure through time.", ["Bar", "Scatter"]
    if n > 2:
        return CHARTS[-1], "Compare pairwise linear associations.", ["Scatter", "Box"]
    if n == 2:
        return (
            "Scatter",
            "Two numeric axes reveal clusters and extremes.",
            ["Line", CHARTS[-1]],
        )
    if n == 1 and len(kinds) > 1:
        return "Box", "Compare a numeric spread across groups.", ["Bar"]
    if n:
        return "Histogram", "Inspect the shape of one numeric distribution.", ["Box"]
    return "Bar", "Compare the frequency of distinct labels.", ["Pie"]


def style(fig, dark=True, height=350, width=None, legend=True):
    ink, grid = ("#dbe5fa", "#29354d") if dark else ("#233354", "#dfe6f0")
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=ink, size=12),
        margin=dict(l=20, r=20, b=32, t=58 if fig.layout.title.text else 20),
        height=height,
        width=width,
        showlegend=legend,
        legend=dict(orientation="h", y=-0.25),
        hoverlabel=dict(bgcolor="#192439" if dark else "#fff", font_color=ink),
    )
    fig.update_xaxes(gridcolor=grid, zerolinecolor=grid, automargin=True)
    fig.update_yaxes(gridcolor=grid, zerolinecolor=grid, automargin=True)
    return fig


def chart(d, cfg, dark=True, limit=4000):
    typ = cfg["type"]
    x = cfg["x"]
    y = cfg.get("y")
    color = cfg.get("color")
    title = cfg.get("title", typ)
    palette = PALETTES[cfg.get("palette", "Orbit")]
    top = cfg.get("top", 15)
    order = cfg.get("sort", "Default")
    agg = cfg.get("agg", "mean")
    sample = typ in ["Scatter", "Line", "Box", "Histogram"] and len(d) > limit
    frame = d.sample(limit, random_state=42) if sample else d
    if color and frame[color].nunique() > 40:
        raise ValueError("Choose a grouping with at most 40 levels.")
    kw = dict(color=color, color_discrete_sequence=palette)
    if typ == CHARTS[-1]:
        fields = cfg.get("fields") or columns(d)[:30]
        if len(fields) < 2:
            raise ValueError("Select two or more numeric fields.")
        fig = px.imshow(
            d[fields].corr(min_periods=2),
            zmin=-1,
            zmax=1,
            color_continuous_scale=["#ec7095", "#7779a3", "#1cc9bc"],
            text_auto=".2f" if len(fields) <= 10 else False,
            aspect="auto",
        )
    elif typ in ["Bar", "Pie"]:
        groups = list(dict.fromkeys([x] + ([color] if color and typ == "Bar" else [])))
        val = "Value"
        while val in d:
            val += "_"
        grouped = d.groupby(groups, observed=True)
        data = (
            (grouped.size() if not y or agg == "count" else grouped[y].agg(agg))
            .rename(val)
            .reset_index()
        )
        keep = data.groupby(x)[val].sum().nlargest(top).index
        data = data[data[x].isin(keep)].sort_values(val, ascending=order == "Ascending")
        if typ == "Pie":
            if (data[val] < 0).any() or not data[val].sum():
                raise ValueError(
                    "Pie slices require nonnegative values with a positive total."
                )
            fig = px.pie(
                data, names=x, values=val, hole=0.52, color_discrete_sequence=palette
            )
        else:
            fig = px.bar(data, x=x, y=val, barmode="group", **kw)
        fig.update_yaxes(title=agg if y else "Count")
    elif typ == "Histogram":
        fig = px.histogram(frame, x=x, nbins=cfg.get("bins", 30), **kw)
    elif typ == "Box":
        fig = px.box(frame, x=x if y else None, y=y or x, **kw)
    elif typ == "Scatter":
        fig = px.scatter(frame, x=x, y=y, opacity=0.68, **kw)
    elif typ == "Line":
        frame = frame.sort_values(x, ascending=order != "Descending")
        fig = px.line(frame, x=x, y=y, **kw)
    else:
        raise ValueError("Unknown chart.")
    fig.update_layout(title=title)
    if cfg.get("xlabel"):
        fig.update_xaxes(title=cfg["xlabel"])
    if cfg.get("ylabel"):
        fig.update_yaxes(title=cfg["ylabel"])
    return style(
        fig, dark, cfg.get("height", 400), cfg.get("width"), cfg.get("legend", True)
    ), sample


def gauge(score, dark):
    f = go.Figure(
        go.Pie(
            values=[score, 100 - score],
            labels=["Health", "Remaining"],
            hole=0.86,
            sort=False,
            direction="clockwise",
            textinfo="none",
            marker=dict(
                colors=["#29c9b2", "#2a3550" if dark else "#e1e9f3"], line=dict(width=0)
            ),
            hovertemplate="%{label} · %{value:.2f}<extra></extra>",
        )
    )
    f.add_annotation(
        text=f"<b>{score:.1f}</b><br>out of 100", showarrow=False, font_size=20
    )
    return style(f, dark, 196, legend=False).update_layout(
        margin=dict(t=6, b=6, l=0, r=0)
    )
