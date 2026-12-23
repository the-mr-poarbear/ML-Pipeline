import pandas as pd
import streamlit as st
from sklearn.datasets import load_diabetes, load_iris

from utils import clear_downstream_state, read_uploaded_file, show_dataset_metrics


def render_upload_tab() -> None:
    col_train, col_test = st.columns(2, gap="large")

    with col_train:
        st.subheader("Training Dataset (Required)")
        uploaded_train = st.file_uploader(
            "Upload training file",
            type=["csv", "xlsx", "parquet"],
            key="train_uploader",
        )

        if uploaded_train is not None:
            if st.session_state.get("df_name") != uploaded_train.name:
                try:
                    df = read_uploaded_file(uploaded_train)
                except Exception as e:
                    st.error(f"Could not read `{uploaded_train.name}`: {e}")
                else:
                    st.session_state["df"] = df
                    st.session_state["df_name"] = uploaded_train.name
                    clear_downstream_state()
                    st.toast(f"Loaded training dataset: {uploaded_train.name}", icon="✅")


    with col_test:
        st.subheader("Test Dataset (Optional)")
        uploaded_test = st.file_uploader(
            "Upload separate test file (labeled or unlabeled)",
            type=["csv", "xlsx", "parquet"],
            key="test_uploader",
            help=(
                "If this file includes the target column, it will be used to evaluate metrics. "
                "If it does not, the app will generate downloadable predictions."
            ),
        )

        if uploaded_test is not None:
            if st.session_state.get("test_df_name") != uploaded_test.name:
                try:
                    test_df = read_uploaded_file(uploaded_test)
                except Exception as e:
                    st.error(f"Could not read `{uploaded_test.name}`: {e}")
                else:
                    st.session_state["test_df"] = test_df
                    st.session_state["test_df_name"] = uploaded_test.name
                    st.toast(f"Loaded test dataset: {uploaded_test.name}", icon="✅")

        if "test_df" in st.session_state:
            st.caption(
                f"Currently loaded: **{st.session_state.get('test_df_name', 'Test dataset')}**"
            )
            if st.button("Remove Test Dataset", width="stretch"):
                st.session_state.pop("test_df", None)
                st.session_state.pop("test_df_name", None)
                st.rerun()

    st.divider()

    if "df" in st.session_state:
        df: pd.DataFrame = st.session_state["df"]
        train_name = st.session_state.get("df_name", "Training Dataset")

        if "test_df" in st.session_state:
            tab_train, tab_test = st.tabs(
                [
                    f"Training Preview ({train_name})",
                    f"Test Preview ({st.session_state.get('test_df_name', 'Test')})",
                ]
            )
            with tab_train:
                show_dataset_metrics(df)
                st.dataframe(df.head(50), width="stretch")
            with tab_test:
                test_df = st.session_state["test_df"]
                show_dataset_metrics(test_df)
                st.dataframe(test_df.head(50), width="stretch")
        else:
            st.subheader(f"Preview: {train_name}")
            show_dataset_metrics(df)
            st.dataframe(df.head(50), width="stretch")

        st.caption(
            "When you're ready, switch to the **2. Preprocessing** tab above. "
            "You can come back here anytime without losing your selections."
        )
    else:
        st.info(
            "Upload a CSV, Excel, or Parquet file (or pick a sample dataset) to get started."
        )
