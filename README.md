# 🧪 ML Pipeline

An interactive **Streamlit** app for building, configuring, and evaluating end-to-end machine learning pipelines on tabular datasets—with no boilerplate required.

Everything lives in a single tabbed interface so you can jump back to inspect your data anytime without losing your selections or trained results.

## Features

### 1. Upload Data
- Supports **CSV**, **Excel** (`.xlsx`), and **Parquet** files.
- Optional **separate test dataset** uploader (works for both labeled evaluation and unlabeled prediction files).
- Built-in sample datasets (**Iris** for classification, **Diabetes** for regression) for quick testing.
- Dataset KPIs (rows, columns, missing cells, duplicate rows) and data preview tables.

### 2. Preprocessing
- Interactive **target** and **feature** column selection (live-synced across tabs).
- Warnings for high-cardinality categorical columns and missing columns in separate test files.
- Exploration tabs:
  - **Overview & Description** (dtypes, missing values, unique counts, summary stats)
  - **Feature & Target Shape** (interactive distributions & class balance)
  - **Correlation Heatmap** (numeric feature correlations)
- Configurable **numeric & categorical imputation**, **scaling** (`StandardScaler`, `MinMaxScaler`, `RobustScaler`, or `None`), and a **One-Hot Encoding toggle** (choose exact columns to encode, or fall back to `OrdinalEncoder` / passthrough).

### 3. Model Training
- Auto-suggested **Classification** or **Regression** task type (with manual override).
- Two test modes:
  - **Split training data** (`train_test_split` with test size, random seed, and stratify option).
  - **Use separate test file** (Evaluation Mode if `target` is present, Prediction Mode with CSV export if absent).
- Models included:
  - **Classification:** Random Forest, Gradient Boosting, XGBoost\*, SGD (Gradient Descent), Logistic Regression, SVM (SVC)
  - **Regression:** Random Forest, Gradient Boosting, XGBoost\*, SGD (Gradient Descent), Ridge Regression, SVM (SVR)
- Leakage-free `scikit-learn` `ColumnTransformer` + `Pipeline` fit only on the training data.
- Visualizations & metrics:
  - **Classification:** Accuracy, Precision, Recall, F1 Score, Confusion Matrix
  - **Regression:** MAE, RMSE, R², **log-based errors** (MALE, MSLE, RMSLE), Actual vs. Predicted and Residuals plots (with original / `log1p` scale toggle)
- One-click **CSV download** for test predictions.
- Persistent **Pipeline Status** sidebar and latest training result.

*\*XGBoost appears automatically in the model dropdown when `xgboost` is installed.*

## Project Structure

```text
ML Pipeline/
├── app.py                  # Entry point & tabbed layout
├── utils.py                # Shared loaders, metrics & sidebar status
├── views/
│   ├── upload.py           # Tab 1: Upload Data
│   ├── preprocessing.py    # Tab 2: Preprocessing & EDA
│   └── training.py         # Tab 3: Training & Evaluation
├── requirements.txt
└── .gitignore
```

## Setup & Usage

1. **Create and activate a virtual environment:**
   ```powershell
   python -m venv venv
   .\venv\Scripts\Activate.ps1
   ```

2. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Run the app:**
   ```powershell
   streamlit run app.py --server.runOnSave true
   ```

   Open `http://localhost:8501` in your browser.
