import pandas as pd
import plotly.express as px
import streamlit as st


def render_preprocessing_tab() -> None:
    if "df" not in st.session_state:
        st.info("Upload a training dataset in the **1. Upload Data** tab first.")
        return

    df: pd.DataFrame = st.session_state["df"]
    all_cols = df.columns.tolist()

    col_t, col_f = st.columns([1, 2], gap="large")
    with col_t:
        target = st.selectbox(
            "Target column",
            all_cols,
            index=len(all_cols) - 1,
            key="prep_target",
        )

    feature_candidates = [c for c in all_cols if c != target]

    # If the user previously picked features, keep valid ones; otherwise default to all
    if "prep_features" in st.session_state:
        st.session_state["prep_features"] = [
            c for c in st.session_state["prep_features"] if c in feature_candidates
        ]

    with col_f:
        features = st.multiselect(
            "Feature columns",
            feature_candidates,
            default=feature_candidates,
            key="prep_features",
        )

    if not features:
        st.warning("Select at least one feature column to continue.")
        st.session_state["target"] = target
        st.session_state["features"] = []
        return

    num_features = df[features].select_dtypes(include="number").columns.tolist()
    cat_features = [c for c in features if c not in num_features]
    st.caption(
        f"Selected **{len(features)}** features: "
        f"**{len(num_features)}** numeric, **{len(cat_features)}** categorical."
    )

    # Helpful schema & cardinality warnings
    if "test_df" in st.session_state:
        test_df: pd.DataFrame = st.session_state["test_df"]
        missing_in_test = [c for c in features if c not in test_df.columns]
        if missing_in_test:
            st.warning(
                "Your separate test file is missing these selected feature columns: "
                + ", ".join(f"`{c}`" for c in missing_in_test)
            )

    high_card_cols = [c for c in cat_features if df[c].nunique(dropna=True) > 50]
    if high_card_cols:
        st.warning(
            "High-cardinality categorical columns (>50 unique values) may slow down "
            "One-Hot Encoding or use lots of memory: "
            + ", ".join(f"`{c}` ({df[c].nunique(dropna=True)})" for c in high_card_cols)
        )

    st.divider()

    # Exploration sub-tabs
    tab1, tab2, tab3 = st.tabs(
        ["Overview & Description", "Feature & Target Shape", "Correlation Heatmap"]
    )

    with tab1:
        st.subheader("Feature Summary")
        summary = pd.DataFrame(
            {
                "dtype": df[features].dtypes.astype(str),
                "missing": df[features].isna().sum(),
                "missing_%": (df[features].isna().mean() * 100).round(2),
                "unique": df[features].nunique(),
            }
        )
        st.dataframe(summary, width="stretch")

        st.subheader("Statistical Description")
        st.dataframe(df[features].describe(include="all").T, width="stretch")

    with tab2:
        col_inspect, col_target_plot = st.columns(2, gap="large")

        with col_inspect:
            selected_feature = st.selectbox(
                "Inspect feature", features, key="prep_inspect_feature"
            )
            col_data = df[selected_feature]

            if pd.api.types.is_numeric_dtype(col_data):
                fig = px.histogram(
                    df,
                    x=selected_feature,
                    marginal="box",
                    title=f"Distribution of {selected_feature}",
                )
            else:
                counts = col_data.astype(str).value_counts().head(25).reset_index()
                counts.columns = [selected_feature, "count"]
                fig = px.bar(
                    counts,
                    x=selected_feature,
                    y="count",
                    title=f"Top Counts of {selected_feature}",
                )
            st.plotly_chart(fig, width="stretch")
            with st.expander("View statistical description"):
                st.write(col_data.describe())

        with col_target_plot:
            st.write(f"**Target:** `{target}`")
            target_data = df[target]
            if pd.api.types.is_numeric_dtype(target_data) and target_data.nunique() > 15:
                fig_t = px.histogram(
                    df,
                    x=target,
                    marginal="box",
                    title=f"Target Distribution: {target}",
                )
            else:
                t_counts = target_data.astype(str).value_counts().reset_index()
                t_counts.columns = [target, "count"]
                fig_t = px.bar(
                    t_counts,
                    x=target,
                    y="count",
                    title=f"Target Class Balance: {target}",
                )
            st.plotly_chart(fig_t, width="stretch")
            with st.expander("View target description"):
                st.write(target_data.describe())

    with tab3:
        if len(num_features) >= 2:
            corr = df[num_features].corr()
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Numeric Feature Correlation Matrix",
            )
            st.plotly_chart(fig_corr, width="stretch")
        else:
            st.info("Select at least 2 numeric features to display a correlation heatmap.")

    st.divider()

    # Preprocessing config — saved live into session_state
    st.subheader("Imputation, Scaling & Encoding")
    c1, c2, c3 = st.columns(3)
    with c1:
        num_impute = st.selectbox(
            "Numeric features imputation",
            ["median", "mean", "most_frequent", "none"],
            key="prep_num_impute",
        )
    with c2:
        cat_impute = st.selectbox(
            "Categorical features imputation",
            ["most_frequent", "constant ('missing')", "none"],
            key="prep_cat_impute",
        )
    with c3:
        scaler = st.selectbox(
            "Scaling method (numeric)",
            ["StandardScaler", "MinMaxScaler", "RobustScaler", "None"],
            key="prep_scaler",
        )

    use_ohe = st.toggle("Enable One-Hot Encoding", value=True, key="prep_use_ohe")

    if use_ohe:
        if "prep_ohe_cols" in st.session_state:
            st.session_state["prep_ohe_cols"] = [
                c for c in st.session_state["prep_ohe_cols"] if c in features
            ]
        ohe_cols = st.multiselect(
            "Columns to One-Hot Encode",
            options=features,
            default=cat_features,
            key="prep_ohe_cols",
            help="Defaults to detected categorical columns. Add numeric-looking categories (e.g., Pclass) if needed.",
        )
        cat_fallback = st.session_state.get("prep_cat_fallback", "OrdinalEncoder")
    else:
        ohe_cols = []
        cat_fallback = st.radio(
            "Fallback for remaining categorical columns",
            ["OrdinalEncoder", "None (passthrough)"],
            horizontal=True,
            key="prep_cat_fallback",
            help="Most scikit-learn models require numeric inputs, so OrdinalEncoder is recommended when One-Hot Encoding is off.",
        )

    # Always keep active config in sync automatically (no manual save required)
    st.session_state["target"] = target
    st.session_state["features"] = features
    st.session_state["preprocess_config"] = {
        "num_impute": num_impute,
        "cat_impute": cat_impute,
        "scaler": scaler,
        "use_ohe": use_ohe,
        "ohe_cols": ohe_cols,
        "cat_fallback": cat_fallback,
    }
    st.caption(
        "All preprocessing settings are saved live. Switch to **3. Model Training** whenever you're ready."
    )
