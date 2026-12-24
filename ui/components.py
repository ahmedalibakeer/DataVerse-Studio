import pandas as pd
import streamlit as st

from src.analysis import DEFAULT, health
from src.data_processing import FORMATS, SURVEY, read, sheets
from src.insights import discover
from src.pipeline import Workspace
from src.survey import answers
from src.visualization import chart

S = st.session_state


def init():
    for k, v in dict(
        dark=True,
        limit=4000,
        upload=50,
        rows=30,
        weights=DEFAULT.copy(),
        page="Overview",
        focus=[],
        epoch=0,
    ).items():
        S.setdefault(k, v)


def navigate(page, fields=None):
    S.page = page
    S.focus = fields or []
    S.epoch += 1


def replace(d=None, name="", survey=False):
    for k in list(S):
        if k not in ["dark", "limit", "upload", "rows", "weights", "epoch"]:
            del S[k]
    navigate("Overview")
    if d is not None:
        S.w = Workspace(d, name)
        _ = S.w.current.stats
        S.survey = survey
        S.prefs = {}
        S.included = []
        S.saved_steps = None


def score(snap):
    return health(snap.stats, S.weights)[0]


def findings():
    snap = S.w.current
    if not hasattr(snap, "insights"):
        snap.insights = discover(snap.data, snap.stats)
    return snap.insights


@st.cache_data(show_spinner=False)
def original():
    return read(SURVEY.name, SURVEY.read_bytes())


@st.cache_data(show_spinner=False)
def survey_data():
    return answers(original())


def upload():
    file = st.file_uploader(
        "Upload CSV or Excel",
        type=FORMATS,
        max_upload_size=S.upload,
        label_visibility="collapsed",
    )
    if file:
        try:
            raw = file.getvalue()
            tabs = sheets(file.name, raw, S.upload)
            tab = st.selectbox("Worksheet", tabs) if tabs else 0
            sep = st.selectbox("Delimiter", [",", ";", "\t", "|"]) if not tabs else ","
            if st.button("Open dataset", type="primary", width="stretch"):
                with st.spinner("Reading records and inspecting fields…"):
                    data = read(file.name, raw, tab, sep, S.upload)
                    replace(
                        data,
                        file.name,
                        raw == SURVEY.read_bytes() and tab == "Student Dataset",
                    )
                st.rerun()
        except Exception:
            st.error(
                "Could not read the selected file. Check the format, sheet, encoding, delimiter and size limits."
            )
    elif st.button(
        "Open developer survey",
        icon=":material/arrow_forward:",
        icon_position="right",
        width="stretch",
        type="primary",
    ):
        with st.spinner("Reading the survey workbook…"):
            replace(original(), "survey.xlsx", True)
        st.rerun()


def table(frame, n=None, index=True):
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    if frame.empty:
        st.caption("No matching rows.")
        return
    n = n or S.rows
    body = frame.head(n).to_html(
        index=index,
        escape=True,
        border=0,
        na_rep="—",
        float_format=lambda x: (
            f"{x:,.0f}"
            if float(x).is_integer()
            else f"{x:,.4f}".rstrip("0").rstrip(".")
            if abs(x) >= 0.0001
            else f"{x:.3g}"
        ),
    )
    st.html('<div class="dv-table" tabindex="0">' + body + "</div>")
    if len(frame) > n:
        st.caption(f"Showing {n:,} of {len(frame):,} rows.")


def plot(fig, key=None, width="stretch"):
    st.plotly_chart(
        fig,
        theme=None,
        width=width,
        key=key,
        config={"displaylogo": False, "toImageButtonOptions": {"scale": 2}},
    )


def render(cfg, key, frame=None):
    fig, sampled = chart(
        S.w.current.data if frame is None else frame, cfg, S.dark, S.limit
    )
    plot(fig, key, cfg.get("width") or "stretch")
    if sampled:
        st.caption(
            f"Reproducible sample of {S.limit:,} rows. Statistics use the full table."
        )
    return fig


def changed(note):
    S.epoch += 1
    S.focus = []
    S.notice = note
    st.rerun()


@st.dialog("Confirm change")
def confirm(action):
    st.write(
        {
            "reset": "Discard all working steps and restore the original rows?",
            "replace": "Close this dataset and clear history, charts and preferences?",
            "delete": "Remove the selected chart from this session?",
            "undo": "Undo the most recent processing step?",
        }[action]
    )
    if st.button("Confirm", type="primary"):
        if action == "replace":
            replace()
            st.rerun()
        elif action == "delete":
            del S.w.gallery[S.delete_id]
            S.included = [k for k in S.included if k != S.delete_id]
        elif action == "reset":
            S.w.reset()
        else:
            S.w.undo()
        changed("Change applied.")


def controls():
    a, b = st.columns(2)
    if a.button(
        "Undo latest",
        disabled=len(S.w.history) == 1,
        icon=":material/undo:",
        width="stretch",
    ):
        confirm("undo")
    if b.button("Reset pipeline", disabled=len(S.w.history) == 1, width="stretch"):
        confirm("reset")
