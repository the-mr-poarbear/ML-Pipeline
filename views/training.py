import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import (
    LogisticRegression,
    Ridge,
    SGDClassifier,
    SGDRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_log_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
    root_mean_squared_log_error,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.svm import SVC, SVR

try:
    from xgboost import XGBClassifier, XGBRegressor

    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

from utils import read_uploaded_file


def build_preprocessor(X_df: pd.DataFrame, config: dict) -> ColumnTransformer:
    use_ohe = config.get("use_ohe", True)
    ohe_cols = (
        [c for c in config.get("ohe_cols", []) if c in X_df.columns]
        if use_ohe
        else []
    )
    num_cols = [
        c for c in X_df.select_dtypes(include="number").columns if c not in ohe_cols
    ]
    other_cat_cols = [
        c for c in X_df.columns if c not in num_cols and c not in ohe_cols
    ]

    num_steps = []
    if config["num_impute"] != "none":
        num_steps.append(("imputer", SimpleImputer(strategy=config["num_impute"])))

    scalers = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
    }
    if config["scaler"] in scalers:
        num_steps.append(("scaler", scalers[config["scaler"]]))

    def make_cat_imputer():
        if config["cat_impute"] == "most_frequent":
            return [("imputer", SimpleImputer(strategy="most_frequent"))]
        if config["cat_impute"] == "constant ('missing')":
            return [
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing"))
            ]
        return []

    transformers = []
    if num_cols:
        transformers.append(
            ("num", Pipeline(num_steps) if num_steps else "passthrough", num_cols)
        )
    if ohe_cols:
        ohe_steps = make_cat_imputer() + [
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
        transformers.append(("ohe", Pipeline(ohe_steps), ohe_cols))
    if other_cat_cols:
        other_steps = make_cat_imputer()
        if config.get("cat_fallback", "OrdinalEncoder") == "OrdinalEncoder":
            other_steps.append(
                (
                    "encoder",
                    OrdinalEncoder(
                        handle_unknown="use_encoded_value", unknown_value=-1
                    ),
                )
            )
        transformers.append(
            (
                "cat_other",
                Pipeline(other_steps) if other_steps else "passthrough",
                other_cat_cols,
            )
        )

    return ColumnTransformer(transformers)


def render_training_tab() -> None:
    if "df" not in st.session_state:
        st.info("Upload a training dataset in the **1. Upload Data** tab first.")
        return

    if not st.session_state.get("features") or "preprocess_config" not in st.session_state:
        st.info(
            "Select at least one feature column in the **2. Preprocessing** tab first."
        )
        return

    df: pd.DataFrame = st.session_state["df"]
    target: str = st.session_state["target"]
    features: list[str] = st.session_state["features"]
    cfg: dict = st.session_state["preprocess_config"]

    dropped_target_rows = int(df[target].isna().sum())
    clean_df = df.dropna(subset=[target]).copy()
    if dropped_target_rows > 0:
        st.info(
            f"Dropped **{dropped_target_rows}** training row(s) with missing target (`{target}`)."
        )

    X = clean_df[features]
    y = clean_df[target]

    num_cols_all = X.select_dtypes(include="number").columns.tolist()
    if cfg["num_impute"] == "none" and num_cols_all and X[num_cols_all].isna().any().any():
        st.warning(
            "Numeric imputation is set to **`none`**, but numeric features contain missing values. "
            "Most models and scalers will fail unless you enable imputation in **2. Preprocessing**."
        )

    # Problem type (auto-suggest)
    is_likely_clf = (not pd.api.types.is_numeric_dtype(y)) or (y.nunique() <= 15)
    task_type = st.radio(
        "Task Type",
        ["Classification", "Regression"],
        index=0 if is_likely_clf else 1,
        horizontal=True,
        key="train_task_type",
    )

    # Evaluation data source
    st.subheader("Evaluation / Test Data Source")
    data_mode = st.radio(
        "How do you want to test the model?",
        ["Split training data", "Use separate test file"],
        index=1 if "test_df" in st.session_state else 0,
        horizontal=True,
        key="train_data_mode",
    )

    test_size = 0.2
    random_state = 42
    stratify_opt = False
    active_test_df: pd.DataFrame | None = None
    test_has_target = False
    test_missing_cols: list[str] = []

    if data_mode == "Split training data":
        col1, col2, col3 = st.columns(3)
        with col1:
            test_size = st.slider(
                "Test size", 0.1, 0.5, 0.2, step=0.05, key="train_test_size"
            )
        with col2:
            random_state = st.number_input(
                "Random seed", value=42, step=1, key="train_random_state"
            )
        with col3:
            st.write("")
            stratify_opt = (
                st.checkbox("Stratify split", value=True, key="train_stratify")
                if task_type == "Classification"
                else False
            )
    else:
        uploaded_test_here = st.file_uploader(
            "Upload separate test file (CSV, Excel, Parquet)"
            + (
                f" — leave empty to use `{st.session_state.get('test_df_name')}`"
                if "test_df" in st.session_state
                else ""
            ),
            type=["csv", "xlsx", "parquet"],
            key="training_test_uploader",
        )
        if uploaded_test_here is not None:
            if st.session_state.get("test_df_name") != uploaded_test_here.name:
                try:
                    loaded_t = read_uploaded_file(uploaded_test_here)
                except Exception as e:
                    st.error(f"Could not read `{uploaded_test_here.name}`: {e}")
                else:
                    st.session_state["test_df"] = loaded_t
                    st.session_state["test_df_name"] = uploaded_test_here.name
                    st.toast(f"Loaded test dataset: {uploaded_test_here.name}", icon="✅")

        if "test_df" in st.session_state:
            active_test_df = st.session_state["test_df"]
            test_name = st.session_state.get("test_df_name", "Test dataset")
            test_missing_cols = [c for c in features if c not in active_test_df.columns]
            if test_missing_cols:
                st.error(
                    f"Test file `{test_name}` is missing selected feature columns: "
                    + ", ".join(f"`{c}`" for c in test_missing_cols)
                )
            else:
                test_has_target = target in active_test_df.columns
                if test_has_target:
                    st.success(
                        f"Using `{test_name}` (**{len(active_test_df):,}** rows) in **Evaluation Mode** "
                        f"(target column `{target}` found)."
                    )
                else:
                    st.info(
                        f"Using `{test_name}` (**{len(active_test_df):,}** rows) in **Prediction Mode** "
                        f"(no `{target}` column found — will train on full training data and export predictions)."
                    )
            random_state = st.number_input(
                "Random seed", value=42, step=1, key="train_random_state_sep"
            )
        else:
            st.info(
                "Upload a separate test file above (or switch back to splitting training data)."
            )

    st.divider()

    # Model & Hyperparameters
    st.subheader("Model & Parameters")
    if task_type == "Classification":
        clf_options = [
            "Random Forest",
            "Gradient Boosting",
            *(["XGBoost"] if HAS_XGBOOST else []),
            "SGD (Gradient Descent)",
            "Logistic Regression",
            "SVM (SVC)",
        ]
        model_name = st.selectbox(
            "Choose Model",
            clf_options,
            key="train_clf_model",
        )
        if not HAS_XGBOOST:
            st.caption(
                "Tip: install `xgboost` (`pip install xgboost`) to enable XGBoost."
            )
        p1, p2, p3 = st.columns(3)
        if model_name == "Random Forest":
            with p1:
                n_estimators = st.slider(
                    "n_estimators", 10, 500, 100, step=10, key="clf_rf_n"
                )
            with p2:
                max_depth = st.slider(
                    "max_depth (0 = None)", 0, 30, 0, key="clf_rf_depth"
                )
            model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=None if max_depth == 0 else max_depth,
                random_state=int(random_state),
            )
        elif model_name == "Gradient Boosting":
            with p1:
                n_estimators = st.slider(
                    "n_estimators", 10, 500, 100, step=10, key="clf_gb_n"
                )
            with p2:
                learning_rate = st.number_input(
                    "learning_rate", 0.001, 1.0, 0.1, format="%.3f", key="clf_gb_lr"
                )
            with p3:
                max_depth = st.slider("max_depth", 1, 15, 3, key="clf_gb_depth")
            model = GradientBoostingClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=int(random_state),
            )
        elif model_name == "XGBoost":
            with p1:
                n_estimators = st.slider(
                    "n_estimators", 10, 1000, 200, step=10, key="clf_xgb_n"
                )
            with p2:
                learning_rate = st.number_input(
                    "learning_rate", 0.001, 1.0, 0.1, format="%.3f", key="clf_xgb_lr"
                )
            with p3:
                max_depth = st.slider("max_depth", 1, 15, 6, key="clf_xgb_depth")
            model = XGBClassifier(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=int(random_state),
                eval_metric="logloss",
            )
        elif model_name == "SGD (Gradient Descent)":
            with p1:
                sgd_loss = st.selectbox(
                    "loss",
                    ["log_loss", "hinge", "modified_huber"],
                    key="clf_sgd_loss",
                )
            with p2:
                alpha = st.number_input(
                    "alpha (regularization)",
                    1e-6,
                    1.0,
                    1e-4,
                    format="%.6f",
                    key="clf_sgd_alpha",
                )
            with p3:
                max_iter = st.slider(
                    "max_iter", 100, 5000, 1000, step=100, key="clf_sgd_iter"
                )
            model = SGDClassifier(
                loss=sgd_loss,
                alpha=alpha,
                max_iter=max_iter,
                random_state=int(random_state),
            )
        elif model_name == "Logistic Regression":
            with p1:
                c_val = st.number_input(
                    "C (regularization)", 0.01, 100.0, 1.0, key="clf_lr_c"
                )
            with p2:
                max_iter = st.slider(
                    "max_iter", 100, 2000, 500, step=100, key="clf_lr_iter"
                )
            model = LogisticRegression(C=c_val, max_iter=max_iter)
        else:
            with p1:
                c_val = st.number_input("C", 0.01, 100.0, 1.0, key="clf_svc_c")
            with p2:
                kernel = st.selectbox(
                    "kernel", ["rbf", "linear", "poly"], key="clf_svc_kernel"
                )
            model = SVC(C=c_val, kernel=kernel, probability=True)
    else:
        reg_options = [
            "Random Forest",
            "Gradient Boosting",
            *(["XGBoost"] if HAS_XGBOOST else []),
            "SGD (Gradient Descent)",
            "Ridge Regression",
            "SVM (SVR)",
        ]
        model_name = st.selectbox(
            "Choose Model",
            reg_options,
            key="train_reg_model",
        )
        if not HAS_XGBOOST:
            st.caption(
                "Tip: install `xgboost` (`pip install xgboost`) to enable XGBoost."
            )
        p1, p2, p3 = st.columns(3)
        if model_name == "Random Forest":
            with p1:
                n_estimators = st.slider(
                    "n_estimators", 10, 500, 100, step=10, key="reg_rf_n"
                )
            with p2:
                max_depth = st.slider(
                    "max_depth (0 = None)", 0, 30, 0, key="reg_rf_depth"
                )
            model = RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=None if max_depth == 0 else max_depth,
                random_state=int(random_state),
            )
        elif model_name == "Gradient Boosting":
            with p1:
                n_estimators = st.slider(
                    "n_estimators", 10, 500, 100, step=10, key="reg_gb_n"
                )
            with p2:
                learning_rate = st.number_input(
                    "learning_rate", 0.001, 1.0, 0.1, format="%.3f", key="reg_gb_lr"
                )
            with p3:
                max_depth = st.slider("max_depth", 1, 15, 3, key="reg_gb_depth")
            model = GradientBoostingRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=int(random_state),
            )
        elif model_name == "XGBoost":
            with p1:
                n_estimators = st.slider(
                    "n_estimators", 10, 1000, 200, step=10, key="reg_xgb_n"
                )
            with p2:
                learning_rate = st.number_input(
                    "learning_rate", 0.001, 1.0, 0.1, format="%.3f", key="reg_xgb_lr"
                )
            with p3:
                max_depth = st.slider("max_depth", 1, 15, 6, key="reg_xgb_depth")
            model = XGBRegressor(
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                max_depth=max_depth,
                random_state=int(random_state),
            )
        elif model_name == "SGD (Gradient Descent)":
            with p1:
                sgd_loss = st.selectbox(
                    "loss",
                    ["squared_error", "huber", "epsilon_insensitive"],
                    key="reg_sgd_loss",
                )
            with p2:
                alpha = st.number_input(
                    "alpha (regularization)",
                    1e-6,
                    1.0,
                    1e-4,
                    format="%.6f",
                    key="reg_sgd_alpha",
                )
            with p3:
                max_iter = st.slider(
                    "max_iter", 100, 5000, 1000, step=100, key="reg_sgd_iter"
                )
            model = SGDRegressor(
                loss=sgd_loss,
                alpha=alpha,
                max_iter=max_iter,
                random_state=int(random_state),
            )
        elif model_name == "Ridge Regression":
            with p1:
                alpha = st.number_input(
                    "alpha (regularization)", 0.01, 100.0, 1.0, key="reg_ridge_alpha"
                )
            model = Ridge(alpha=alpha)
        else:
            with p1:
                c_val = st.number_input("C", 0.01, 100.0, 1.0, key="reg_svr_c")
            with p2:
                kernel = st.selectbox(
                    "kernel", ["rbf", "linear", "poly"], key="reg_svr_kernel"
                )
            model = SVR(C=c_val, kernel=kernel)

    st.write("")
    disable_train = data_mode == "Use separate test file" and (
        active_test_df is None or bool(test_missing_cols)
    )
    train_clicked = st.button(
        "Train & Evaluate Model"
        if (data_mode == "Split training data" or test_has_target)
        else "Train & Predict on Test File",
        type="primary",
        disabled=disable_train,
    )

    if train_clicked:
        try:
            label_encoder = None
            y_data = y
            if task_type == "Classification" and (
                (not pd.api.types.is_numeric_dtype(y)) or model_name == "XGBoost"
            ):
                label_encoder = LabelEncoder()
                y_data = label_encoder.fit_transform(
                    y if pd.api.types.is_numeric_dtype(y) else y.astype(str)
                )

            if data_mode == "Split training data":
                stratify_arg = y_data if stratify_opt else None
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y_data,
                    test_size=test_size,
                    random_state=int(random_state),
                    stratify=stratify_arg,
                )
                prediction_only = False
            else:
                X_train, y_train = X, y_data
                if test_has_target:
                    clean_test = active_test_df.dropna(subset=[target]).copy()
                    X_test = clean_test[features]
                    if label_encoder is not None:
                        y_test = label_encoder.transform(clean_test[target].astype(str))
                    else:
                        y_test = clean_test[target]
                    prediction_only = False
                else:
                    X_test = active_test_df[features].copy()
                    y_test = None
                    prediction_only = True

            pipeline = Pipeline(
                [
                    ("preprocess", build_preprocessor(X_train, cfg)),
                    ("model", model),
                ]
            )

            with st.spinner("Training model..."):
                pipeline.fit(X_train, y_train)
                y_pred = pipeline.predict(X_test)

            pred_display = (
                label_encoder.inverse_transform(y_pred)
                if label_encoder is not None
                else y_pred
            )

            if prediction_only:
                pred_out = active_test_df.copy()
                pred_out[f"predicted_{target}"] = pred_display
                st.session_state["last_result"] = {
                    "prediction_only": True,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "pred_out": pred_out,
                    "model_name": model_name,
                }
            else:
                actual_display = (
                    label_encoder.inverse_transform(y_test)
                    if label_encoder is not None
                    else y_test
                )
                labels = (
                    label_encoder.classes_
                    if label_encoder is not None
                    else sorted(pd.Series(y_data).unique())
                )
                st.session_state["last_result"] = {
                    "prediction_only": False,
                    "task_type": task_type,
                    "model_name": model_name,
                    "n_train": len(X_train),
                    "n_test": len(X_test),
                    "y_test": y_test,
                    "y_pred": y_pred,
                    "actual_display": actual_display,
                    "pred_display": pred_display,
                    "labels": [str(l) for l in labels],
                }
        except Exception as e:
            st.error(f"Training failed: {e}")

    # Persist and display the latest result even when switching tabs
    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        st.divider()
        st.subheader(f"Latest Result ({res['model_name']})")

        if res["prediction_only"]:
            st.success(
                f"Trained on **{res['n_train']:,}** rows and generated predictions for "
                f"**{res['n_test']:,}** test rows."
            )
            st.dataframe(res["pred_out"].head(50), width="stretch")
            st.download_button(
                "Download Predictions (CSV)",
                data=res["pred_out"].to_csv(index=False).encode("utf-8"),
                file_name="predictions.csv",
                mime="text/csv",
                type="primary",
            )
        else:
            st.success(
                f"Trained on **{res['n_train']:,}** rows, evaluated on **{res['n_test']:,}** rows."
            )
            y_test = res["y_test"]
            y_pred = res["y_pred"]

            if res["task_type"] == "Classification":
                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.3f}")
                c2.metric(
                    "Precision",
                    f"{precision_score(y_test, y_pred, average='weighted', zero_division=0):.3f}",
                )
                c3.metric(
                    "Recall",
                    f"{recall_score(y_test, y_pred, average='weighted', zero_division=0):.3f}",
                )
                c4.metric(
                    "F1 Score",
                    f"{f1_score(y_test, y_pred, average='weighted', zero_division=0):.3f}",
                )

                cm = confusion_matrix(y_test, y_pred)
                fig_cm = px.imshow(
                    cm,
                    text_auto=True,
                    x=res["labels"],
                    y=res["labels"],
                    labels={"x": "Predicted", "y": "Actual"},
                    title="Confusion Matrix",
                )
                st.plotly_chart(fig_cm, width="stretch")
            else:
                y_true_arr = np.asarray(y_test, dtype=float)
                y_pred_arr = np.asarray(y_pred, dtype=float)

                c1, c2, c3 = st.columns(3)
                c1.metric("MAE", f"{mean_absolute_error(y_true_arr, y_pred_arr):.3f}")
                c2.metric("RMSE", f"{root_mean_squared_error(y_true_arr, y_pred_arr):.3f}")
                c3.metric("R²", f"{r2_score(y_true_arr, y_pred_arr):.3f}")

                can_log = bool(np.all(y_true_arr >= 0))
                if can_log:
                    neg_pred_count = int(np.sum(y_pred_arr < 0))
                    y_pred_clipped = np.clip(y_pred_arr, 0, None)
                    msle = mean_squared_log_error(y_true_arr, y_pred_clipped)
                    rmsle = root_mean_squared_log_error(y_true_arr, y_pred_clipped)
                    male = float(
                        np.mean(np.abs(np.log1p(y_true_arr) - np.log1p(y_pred_clipped)))
                    )

                    lc1, lc2, lc3 = st.columns(3)
                    lc1.metric("MALE (Log MAE)", f"{male:.4f}")
                    lc2.metric("MSLE", f"{msle:.4f}")
                    lc3.metric("RMSLE", f"{rmsle:.4f}")
                    if neg_pred_count > 0:
                        st.caption(
                            f"Note: {neg_pred_count} negative prediction(s) were clipped to `0` to compute log errors."
                        )
                else:
                    st.info(
                        "Log-based errors (MALE, MSLE, RMSLE) are unavailable because the actual target contains negative values."
                    )

                plot_scale = "Original scale"
                if can_log:
                    plot_scale = st.radio(
                        "Plot scale",
                        ["Original scale", "Log scale (log1p)"],
                        horizontal=True,
                        key="reg_plot_scale",
                    )

                if plot_scale == "Log scale (log1p)":
                    plot_actual = np.log1p(y_true_arr)
                    plot_pred = np.log1p(np.clip(y_pred_arr, 0, None))
                    axis_suffix = " (log1p)"
                else:
                    plot_actual = y_true_arr
                    plot_pred = y_pred_arr
                    axis_suffix = ""

                res_df = pd.DataFrame(
                    {
                        "Actual": plot_actual,
                        "Predicted": plot_pred,
                        "Residual": plot_actual - plot_pred,
                    }
                )
                r1, r2 = st.columns(2)
                with r1:
                    fig_pred = px.scatter(
                        res_df,
                        x="Actual",
                        y="Predicted",
                        title=f"Actual vs Predicted{axis_suffix}",
                    )
                    min_v = float(min(res_df["Actual"].min(), res_df["Predicted"].min()))
                    max_v = float(max(res_df["Actual"].max(), res_df["Predicted"].max()))
                    fig_pred.add_shape(
                        type="line",
                        x0=min_v,
                        y0=min_v,
                        x1=max_v,
                        y1=max_v,
                        line=dict(color="red", dash="dash"),
                    )
                    st.plotly_chart(fig_pred, width="stretch")
                with r2:
                    fig_res = px.scatter(
                        res_df,
                        x="Predicted",
                        y="Residual",
                        title=f"Residuals vs Predicted{axis_suffix}",
                    )
                    fig_res.add_hline(y=0, line_dash="dash", line_color="red")
                    st.plotly_chart(fig_res, width="stretch")

            pred_df = pd.DataFrame(
                {"Actual": res["actual_display"], "Predicted": res["pred_display"]}
            )
            st.download_button(
                "Download Test Predictions (CSV)",
                data=pred_df.to_csv(index=False).encode("utf-8"),
                file_name="test_predictions.csv",
                mime="text/csv",
            )
