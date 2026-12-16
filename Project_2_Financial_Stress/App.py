
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Financial Stress Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Financial Stress Prediction")
st.write(
    "Upload six months of mobile-money customer history "
    "to estimate the probability of liquidity stress "
    "in the next 30 days."
)


# --------------------------------------------------
# 2. LOAD SAVED MODEL ARTIFACTS
# --------------------------------------------------

BASE_DIR = Path(__file__).parent
ARTIFACT_DIR = BASE_DIR / "artifacts"

@st.cache_resource
def load_artifacts():
    model = joblib.load(
        ARTIFACT_DIR / "financial_stress_model.joblib"
    )
    feature_columns = joblib.load(
        ARTIFACT_DIR / "feature_columns.joblib"
    )
    threshold = joblib.load(
        ARTIFACT_DIR / "risk_threshold.joblib"
    )

    return model, feature_columns, threshold


try:
    model, feature_columns, threshold = load_artifacts()
except Exception as error:
    st.error(f"Could not load model artifacts: {error}")
    st.stop()


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

def engineer_financial_features(data):
    data = data.copy()

    # Balance features
    data["recent_avg_balance"] = data[
        ["m1_daily_avg_bal", "m2_daily_avg_bal", "m3_daily_avg_bal"]
    ].mean(axis=1)

    data["historical_avg_balance"] = data[
        ["m4_daily_avg_bal", "m5_daily_avg_bal", "m6_daily_avg_bal"]
    ].mean(axis=1)

    data["balance_change_ratio"] = (
        (data["recent_avg_balance"] - data["historical_avg_balance"])
        / data["historical_avg_balance"]
    )

    # Incoming and outgoing transaction features
    incoming_columns = [
        f"m{i}_received_total_value" for i in range(1, 7)
    ]
    outgoing_columns = [
        f"m{i}_mm_send_total_value" for i in range(1, 7)
    ]

    data["recent_avg_incoming"] = data[
        incoming_columns[:3]
    ].mean(axis=1)

    data["historical_avg_incoming"] = data[
        incoming_columns[3:]
    ].mean(axis=1)

    data["recent_avg_outgoing"] = data[
        outgoing_columns[:3]
    ].mean(axis=1)

    data["historical_avg_outgoing"] = data[
        outgoing_columns[3:]
    ].mean(axis=1)

    data["no_historical_incoming"] = (
        data["historical_avg_incoming"] == 0
    ).astype(int)

    data["no_historical_outgoing"] = (
        data["historical_avg_outgoing"] == 0
    ).astype(int)

    data["incoming_change_ratio"] = (
        (data["recent_avg_incoming"] - data["historical_avg_incoming"])
        / data["historical_avg_incoming"].replace(0, np.nan)
    ).fillna(0)

    data["outgoing_change_ratio"] = (
        (data["recent_avg_outgoing"] - data["historical_avg_outgoing"])
        / data["historical_avg_outgoing"].replace(0, np.nan)
    ).fillna(0)

    data["incoming_log_change"] = (
        np.log1p(data["recent_avg_incoming"])
        - np.log1p(data["historical_avg_incoming"])
    )

    data["outgoing_log_change"] = (
        np.log1p(data["recent_avg_outgoing"])
        - np.log1p(data["historical_avg_outgoing"])
    )

    # Cashflow features
    data["recent_net_cashflow"] = (
        data["recent_avg_incoming"] - data["recent_avg_outgoing"]
    )

    data["historical_net_cashflow"] = (
        data["historical_avg_incoming"] - data["historical_avg_outgoing"]
    )

    data["net_cashflow_change"] = (
        data["recent_net_cashflow"] - data["historical_net_cashflow"]
    )

    return data


# --------------------------------------------------
# 4. FILE UPLOAD
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload customer transaction history (CSV)",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        input_data = pd.read_csv(uploaded_file)
    except Exception as error:
        st.error(f"Could not read the uploaded CSV: {error}")
        st.stop()

    st.subheader("Uploaded data")
    st.write(f"Number of customer records: {len(input_data):,}")
    st.dataframe(input_data.head())

    # Preserve customer IDs if supplied
    if "ID" in input_data.columns:
        customer_ids = input_data["ID"].copy()
    else:
        customer_ids = pd.Series(
            [f"Customer_{i + 1}" for i in range(len(input_data))]
        )

    # Remove ID and target if they are present.
    # Neither is used as a model predictor.
    input_features = input_data.drop(
        columns=["ID", "liquidity_stress_next_30d"],
        errors="ignore"
    )

    # Determine required original predictors.
    engineered_columns = [
        "recent_avg_balance",
        "historical_avg_balance",
        "balance_change_ratio",
        "recent_avg_incoming",
        "historical_avg_incoming",
        "recent_avg_outgoing",
        "historical_avg_outgoing",
        "no_historical_incoming",
        "no_historical_outgoing",
        "incoming_change_ratio",
        "outgoing_change_ratio",
        "incoming_log_change",
        "outgoing_log_change",
        "recent_net_cashflow",
        "historical_net_cashflow",
        "net_cashflow_change"
    ]

    raw_required_columns = [
        column for column in feature_columns
        if column not in engineered_columns
    ]

    missing_columns = [
        column for column in raw_required_columns
        if column not in input_features.columns
    ]

    if missing_columns:
        st.error(
            f"The uploaded file is missing {len(missing_columns)} "
            "required original features."
        )
        st.write("Missing columns:", missing_columns)
        st.stop()

    # Keep only the original features required by the model.
    input_features = input_features[raw_required_columns].copy()

    # Convert numeric predictors and validate categorical predictors.
    categorical_columns = [
        "gender",
        "region",
        "smartphone",
        "segment",
        "earning_pattern"
    ]

    numeric_columns = [
        column for column in raw_required_columns
        if column not in categorical_columns
    ]

    for column in numeric_columns:
        input_features[column] = pd.to_numeric(
            input_features[column],
            errors="coerce"
        )

    # Reject missing values rather than silently changing the data.
    if input_features.isnull().any().any():
        problem_columns = input_features.columns[
            input_features.isnull().any()
        ].tolist()

        st.error(
            "Missing or invalid values were found. "
            "Please correct the uploaded file before prediction."
        )
        st.write("Affected columns:", problem_columns)
        st.stop()

    # Check numerical values for infinity.
    if not np.isfinite(
        input_features[numeric_columns].to_numpy(dtype=float)
    ).all():
        st.error(
            "Infinite numerical values were detected. "
            "Please inspect the uploaded data."
        )
        st.stop()

    # --------------------------------------------------
    # 5. ENGINEER FEATURES AND ALIGN MODEL INPUT
    # --------------------------------------------------

    try:
        engineered_data = engineer_financial_features(
            input_features
        )

        X_prediction = engineered_data[feature_columns].copy()

    except Exception as error:
        st.error(f"Feature preparation failed: {error}")
        st.stop()

    if X_prediction.isnull().any().any():
        st.error(
            "Feature engineering produced missing values. "
            "Please inspect the uploaded records."
        )
        st.stop()

    if not np.isfinite(
        X_prediction.select_dtypes(include=np.number).to_numpy()
    ).all():
        st.error(
            "Feature engineering produced infinite values. "
            "Please inspect the uploaded records."
        )
        st.stop()

    # --------------------------------------------------
    # 6. GENERATE PREDICTIONS
    # --------------------------------------------------

    if st.button("Predict Financial Stress", type="primary"):

        try:
            probabilities = model.predict_proba(X_prediction)[:, 1]

            risk_flags = (
                probabilities >= threshold
            ).astype(int)

            results = pd.DataFrame({
                "ID": customer_ids,
                "liquidity_stress_probability": probabilities,
                "risk_flag": risk_flags
            })

            st.success("Predictions generated successfully.")

            st.subheader("Prediction summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Customers analysed",
                f"{len(results):,}"
            )

            col2.metric(
                "At/above threshold",
                f"{(risk_flags == 1).sum():,}"
            )

            col3.metric(
                "Below threshold",
                f"{(risk_flags == 0).sum():,}"
            )

            st.subheader("Customer prediction results")
            st.dataframe(results)

            csv_output = results.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="Download prediction results",
                data=csv_output,
                file_name="financial_stress_predictions.csv",
                mime="text/csv"
            )

            st.info(
                f"The provisional action threshold is {threshold:.2f}. "
                "A risk flag of 1 means the predicted probability "
                "is at or above this threshold."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# 7. MODEL LIMITATIONS
# --------------------------------------------------

st.divider()

st.caption(
    "Important: This model estimates the probability of future "
    "liquidity stress. A prediction is not confirmation that a "
    "customer is experiencing financial hardship. The 0.30 threshold "
    "is provisional and should be reviewed before operational use. "
    "Predictions should not be used as the sole basis for denying "
    "customers financial services."
)
