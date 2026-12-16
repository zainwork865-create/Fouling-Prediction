"""FoulingAI. Run with: streamlit run streamlit_app.py"""
from pathlib import Path

import streamlit as st

from core import thermal as th
from ui import common as ui

ROOT = Path(__file__).parent
st.set_page_config(page_title="FoulingAI", page_icon=str(ROOT / "static" / "favicon.svg"), layout="wide", initial_sidebar_state="expanded")
st.html("""<style>
.stMainBlockContainer{max-width:1380px;padding-top:2.6rem;padding-bottom:4rem}
.stMetric [data-testid="stMetricValue"]{font-family:"Barlow Semi Condensed",Barlow,sans-serif;font-variant-numeric:tabular-nums}
.brand{display:flex;gap:12px;align-items:center;padding:0 0 6px}.brand b{font:600 23px/1.1 "Barlow Semi Condensed",Barlow,sans-serif;display:block}
.brand span{font-size:14px;color:#8ea2b8}
.big{font:600 68px/1 "Barlow Semi Condensed",Barlow,sans-serif;font-variant-numeric:tabular-nums;color:#e9eff6}
[class*="st-key-panel_"],[data-testid="stMain"] .stMetric[data-testid="stMetric"]:not([class*="st-key-panel_"] *){background:#122033}
[data-testid="stPageLink"] p{white-space:normal!important}[data-testid="stPageLink"] a{align-items:flex-start;height:auto}[data-testid="stPageLink"] a>span:last-child{overflow:visible}
@media(max-width:1100px){[data-testid="stMain"] [data-testid="stHorizontalBlock"]{flex-wrap:wrap}
[data-testid="stMain"] [data-testid="stColumn"]{min-width:100%}
[data-testid="stMain"] [data-testid="stColumn"]:has(.stMetric):not(:has(.stMetric ~ *)):not(:has([data-testid="stColumn"])):not(:has([class*="st-key-panel_"])){min-width:29%;flex:1 1 29%}}
@media(min-width:1101px){[data-testid="stColumn"]:has(.st-key-panel_result){position:sticky;top:3.2rem;align-self:flex-start}}
</style>""")
ui.init_state()

pages = [
    st.Page("views/dashboard.py", title="Dashboard", icon=":material/speed:", default=True),
    st.Page("views/process.py", title="Process system", icon=":material/account_tree:"),
    st.Page("views/predict.py", title="HEPR prediction", icon=":material/tune:"),
    st.Page("views/models.py", title="Model comparison", icon=":material/compare_arrows:"),
    st.Page("views/analysis.py", title="Engineering analysis", icon=":material/science:"),
    st.Page("views/dataset.py", title="Dataset explorer", icon=":material/table_chart:"),
    st.Page("views/report.py", title="Report", icon=":material/description:"),
]
st.logo(str(ROOT / "static" / "logo.svg"), size="large", icon_image=str(ROOT / "static" / "favicon.svg"))
page = st.navigation(pages)

with st.sidebar:
    st.selectbox("Input set", list(th.BASES), key="basis", format_func=lambda b: th.BASES[b]["label"] + ("" if b == "reference" else f" ({len(th.BASES[b]['features'])})"),
                 help="**Leakage-controlled:** leaves out crude outlet temperature, which would give the answer away.  \n"
                      "**Inlet conditions only:** the HEPR normally expected for these feeds.  \n"
                      "**Reference:** the 14 inputs of the original study.")
    st.selectbox("Model", list(th.MODEL_LABELS), key="model", format_func=th.MODEL_LABELS.get, help="Applies to every page.")
    current = st.container(border=True)

page.run()

with current:  # filled last, so it always matches what the page has just done
    r = ui.predict()
    st.metric("Current predicted HEPR", ui.num(r["predicted_hepr"], 3), f"{ui.signed(100 * (r['predicted_hepr'] - 1), 1)}% from design", delta_color="off", delta_arrow="off")
