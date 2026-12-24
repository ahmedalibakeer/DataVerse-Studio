import streamlit as st

from ui import delivery, intelligence, pages
from ui.components import S, init
from ui.theme import apply, asset, landing, shell

st.set_page_config(
    page_title="",
    page_icon=asset("logos/favicon.svg"),
    layout="wide",
    initial_sidebar_state="expanded",
)
init()
apply()
if "w" not in S:
    landing()
else:
    actions = {
        "Data Explorer": pages.explorer,
        "Cleaning Lab": pages.edit,
        "EDA Studio": pages.eda,
        "Chart Studio": pages.charts,
        "Transformation Lab": lambda: pages.edit(True),
        "Export Center": pages.export_center,
    }
    actions.update(
        {
            "Overview": intelligence.overview,
            "Data Quality": intelligence.quality,
            "Smart Insights": intelligence.insights,
            "Pipeline Studio": intelligence.pipeline,
            "Report Studio": delivery.reports,
        }
    )
    # An open session may still point at a page removed during an update.
    if S.page not in actions:
        S.page = "Overview"
        S.focus = []
    shell()
    actions[S.page]()
