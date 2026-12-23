import streamlit as st

from utils import render_sidebar_status
from views.preprocessing import render_preprocessing_tab
from views.training import render_training_tab
from views.upload import render_upload_tab

st.set_page_config(
    page_title="ML Pipeline",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("ML Pipeline")
st.caption(
    "Switch freely between tabs — your selections, preprocessing settings, and trained results stay intact."
)

tab_upload, tab_prep, tab_train = st.tabs(
    ["1. Upload Data", "2. Preprocessing", "3. Model Training"]
)

with tab_upload:
    render_upload_tab()

with tab_prep:
    render_preprocessing_tab()

with tab_train:
    render_training_tab()

# Render sidebar after tabs so it reflects the latest live selections
render_sidebar_status()
