import pandas as pd
import streamlit as st


@st.cache_data(show_spinner=False)
def load_data(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    """Load CSV, Excel, or Parquet bytes into a DataFrame."""
    from io import BytesIO

    buffer = BytesIO(file_bytes)
    lower_name = file_name.lower()
    if lower_name.endswith(".csv"):
        return pd.read_csv(buffer)
    if lower_name.endswith(".xlsx"):
        return pd.read_excel(buffer)
    if lower_name.endswith(".parquet"):
        return pd.read_parquet(buffer)
    raise ValueError(f"Unsupported file format: {file_name}")


def read_uploaded_file(uploaded_file) -> pd.DataFrame:
    return load_data(uploaded_file.getvalue(), uploaded_file.name)


def show_dataset_metrics(df: pd.DataFrame) -> None:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", f"{df.shape[1]:,}")
    c3.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")
    c4.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")


def clear_downstream_state() -> None:
    """Clear selections that depend on the current training dataset schema."""
    for key in [
        "target",
        "features",
        "preprocess_config",
        "last_result",
        "prep_target",
        "prep_features",
        "prep_ohe_cols",
        "prep_inspect_feature",
    ]:
        st.session_state.pop(key, None)


def render_sidebar_status() -> None:
    with st.sidebar:
        st.markdown("### Pipeline Status")

        if "df" in st.session_state:
            df = st.session_state["df"]
            name = st.session_state.get("df_name", "Dataset")
            st.success(f"**Train:** {name}\n\n{df.shape[0]:,} rows × {df.shape[1]:,} cols")
        else:
            st.info("**Train:** Not loaded")

        if "test_df" in st.session_state:
            tdf = st.session_state["test_df"]
            tname = st.session_state.get("test_df_name", "Test dataset")
            st.info(f"**Test:** {tname}\n\n{tdf.shape[0]:,} rows × {tdf.shape[1]:,} cols")
        else:
            st.caption("**Test file:** None (optional)")

        if "target" in st.session_state and "features" in st.session_state:
            st.markdown(
                f"**Target:** `{st.session_state['target']}`  \n"
                f"**Features:** {len(st.session_state['features'])} selected"
            )

        if "preprocess_config" in st.session_state:
            cfg = st.session_state["preprocess_config"]
            ohe_label = (
                f"On ({len(cfg.get('ohe_cols', []))} cols)"
                if cfg.get("use_ohe", True)
                else f"Off ({cfg.get('cat_fallback', 'OrdinalEncoder')})"
            )
            st.caption(
                f"Impute: `{cfg['num_impute']}` / `{cfg['cat_impute']}`  \n"
                f"Scaler: `{cfg['scaler']}`  \n"
                f"One-Hot: `{ohe_label}`"
            )

        if "df" in st.session_state or "test_df" in st.session_state:
            st.divider()
            if st.button("Reset Session", width="stretch"):
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()
