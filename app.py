import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from model_utils import (
    load_data,
    prepare_features,
    train_models,
    get_prediction_frame,
    get_feature_importance,
)

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📉",
    layout="wide",
)

st.title("📉 Customer Churn Prediction")
st.caption("Machine-learning application based on the supplied Customer Churn notebook.")

DATA_PATH = "data/Telco_Customer_Churn.csv"


@st.cache_data
def get_data():
    return load_data(DATA_PATH)


@st.cache_resource
def get_models():
    df = get_data()
    X, y, metadata = prepare_features(df)
    return train_models(X, y, metadata)


try:
    raw_df = get_data()
except FileNotFoundError:
    st.error(
        "Telco_Customer_Churn.csv was not found. "
        "Place the CSV file inside the `data/` folder and restart the app."
    )
    st.stop()

trained = get_models()
models = trained["models"]
X = trained["X"]
y = trained["y"]
metadata = trained["metadata"]
results = trained["results"]
test_data = trained["test_data"]

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Go to",
        ["Dashboard", "Predict Customer", "Model Performance", "Data Explorer"],
    )

    st.divider()
    st.info(
        "The notebook defines churn as a binary classification problem: "
        "No = 0, Yes = 1."
    )

if page == "Dashboard":
    st.subheader("Business Overview")

    c1, c2, c3, c4 = st.columns(4)
    churn_rate = raw_df["Churn"].eq("Yes").mean() * 100

    c1.metric("Customers", f"{len(raw_df):,}")
    c2.metric("Churn Rate", f"{churn_rate:.1f}%")
    c3.metric("Avg Monthly Charges", f"${raw_df['MonthlyCharges'].mean():,.2f}")
    c4.metric("Avg Tenure", f"{raw_df['tenure'].mean():.1f} months")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Churn Distribution")
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.countplot(data=raw_df, x="Churn", ax=ax)
        ax.set_xlabel("Churn")
        ax.set_ylabel("Customers")
        st.pyplot(fig, clear_figure=True)

    with col2:
        st.markdown("### Churn by Contract")
        contract_churn = (
            raw_df.groupby("Contract")["Churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .sort_values(ascending=False)
        )
        fig, ax = plt.subplots(figsize=(7, 4))
        contract_churn.plot(kind="bar", ax=ax)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_xlabel("Contract")
        ax.tick_params(axis="x", rotation=20)
        st.pyplot(fig, clear_figure=True)

    st.markdown("### Key observations")
    st.write(
        "- The model is intended to identify customers at high risk of churn."
    )
    st.write(
        "- Recall and ROC-AUC are emphasized in the notebook because missing a "
        "potential churner can be costly."
    )
    st.write(
        "- Contract type, tenure, services and billing characteristics are among "
        "the available customer attributes."
    )

elif page == "Predict Customer":
    st.subheader("Predict Churn for a Customer")
    st.write("Enter the customer's profile and click **Predict Churn**.")

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)

        with col1:
            gender = st.selectbox("Gender", ["Female", "Male"])
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            tenure = st.number_input("Tenure (months)", 0, 100, 12)
            phone = st.selectbox("Phone Service", ["No", "Yes"])
            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["No", "Yes", "No phone service"],
            )

        with col2:
            internet = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
            )
            online_security = st.selectbox(
                "Online Security", ["No", "Yes", "No internet service"]
            )
            online_backup = st.selectbox(
                "Online Backup", ["No", "Yes", "No internet service"]
            )
            device_protection = st.selectbox(
                "Device Protection", ["No", "Yes", "No internet service"]
            )
            tech_support = st.selectbox(
                "Tech Support", ["No", "Yes", "No internet service"]
            )
            streaming_tv = st.selectbox(
                "Streaming TV", ["No", "Yes", "No internet service"]
            )
            streaming_movies = st.selectbox(
                "Streaming Movies", ["No", "Yes", "No internet service"]
            )

        with col3:
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless = st.selectbox("Paperless Billing", ["No", "Yes"])
            payment = st.selectbox(
                "Payment Method",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )
            monthly = st.number_input(
                "Monthly Charges ($)", min_value=0.0, value=70.0, step=1.0
            )
            total = st.number_input(
                "Total Charges ($)", min_value=0.0, value=1000.0, step=10.0
            )
            model_name = st.selectbox(
                "Prediction Model",
                list(models.keys()),
                index=list(models.keys()).index("Logistic Regression"),
            )

        submitted = st.form_submit_button(
            "🔮 Predict Churn", type="primary", use_container_width=True
        )

    if submitted:
        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": 1 if senior == "Yes" else 0,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple_lines,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total,
        }])

        prediction, probability = get_prediction_frame(
            customer, models[model_name], metadata
        )

        st.divider()
        if prediction == 1:
            st.error(
                f"⚠️ **High churn risk** — estimated probability: "
                f"**{probability:.1%}**"
            )
            st.warning(
                "Recommended action: consider proactive retention outreach, "
                "service review, or an appropriate customer offer."
            )
        else:
            st.success(
                f"✅ **Low churn risk** — estimated probability: "
                f"**{probability:.1%}**"
            )

        st.caption(f"Model used: {model_name}")

elif page == "Model Performance":
    st.subheader("Model Comparison")

    display_results = results.copy()
    display_results["Accuracy"] = display_results["Accuracy"].map(lambda x: f"{x:.3f}")
    display_results["ROC AUC"] = display_results["ROC AUC"].map(lambda x: f"{x:.3f}")
    st.dataframe(display_results, use_container_width=True, hide_index=True)

    st.markdown("### Best model by ROC-AUC")
    best_model = trained["best_model"]
    best_score = float(
        results.loc[results["Model"] == best_model, "ROC AUC"].iloc[0]
    )
    st.metric("Best Model", best_model)
    st.metric("Cross-validated ROC-AUC", f"{best_score:.3f}")

    st.markdown("### Feature importance / coefficients")
    selected = st.selectbox("Model", list(models.keys()), index=0)
    importance = get_feature_importance(
        models[selected], metadata["feature_names"]
    )

    if importance is not None:
        st.dataframe(importance.head(20), use_container_width=True, hide_index=True)

elif page == "Data Explorer":
    st.subheader("Data Explorer")

    tab1, tab2, tab3 = st.tabs(["Preview", "Summary", "Missing Values"])

    with tab1:
        st.dataframe(raw_df.head(100), use_container_width=True, hide_index=True)

    with tab2:
        st.dataframe(raw_df.describe(include="all").T, use_container_width=True)

    with tab3:
        missing = pd.DataFrame({
            "Missing Values": raw_df.isnull().sum(),
            "Percentage": (raw_df.isnull().mean() * 100).round(2),
        }).sort_values("Missing Values", ascending=False)
        st.dataframe(missing, use_container_width=True)
