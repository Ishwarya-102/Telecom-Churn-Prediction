import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier



def load_data(path: str) -> pd.DataFrame:
    """Load and minimally clean the source Telco churn dataset."""
    df = pd.read_csv(path)

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"], errors="coerce"
        )

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Apply the feature engineering used in the supplied notebook."""
    data = df.copy()

    if "customerID" in data.columns:
        data = data.drop(columns=["customerID"])

    if "TotalCharges" in data.columns:
        data["TotalCharges"] = pd.to_numeric(
            data["TotalCharges"], errors="coerce"
        )
        data["TotalCharges"] = data["TotalCharges"].fillna(
            data["TotalCharges"].median()
        )

    if "CustomerLifetimeValue" not in data.columns:
        data["CustomerLifetimeValue"] = (
            data["MonthlyCharges"] * data["tenure"]
        )

    if "AvgMonthlyRevenue" not in data.columns:
        data["AvgMonthlyRevenue"] = (
            data["TotalCharges"] / (data["tenure"] + 1)
        )

    if "HighMonthlyCharges" not in data.columns:
        median_charge = data["MonthlyCharges"].median()
        data["HighMonthlyCharges"] = np.where(
            data["MonthlyCharges"] > median_charge, 1, 0
        )

    if "LongTermCustomer" not in data.columns:
        data["LongTermCustomer"] = np.where(
            data["tenure"] >= 24, 1, 0
        )

    if "Churn" in data.columns:
        data["Churn"] = data["Churn"].map({"No": 0, "Yes": 1})

    return data


def prepare_features(df: pd.DataFrame):
    data = add_features(df)

    if "Churn" not in data.columns:
        raise ValueError("The dataset must contain a 'Churn' column.")

    X = data.drop(columns=["Churn"])
    y = data["Churn"].astype(int)

    numeric_cols = X.select_dtypes(
        include=["int64", "float64", "int32", "float32"]
    ).columns.tolist()
    categorical_cols = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                drop="first",
                sparse_output=False,
            ),
        ),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ],
        remainder="drop",
    )

    metadata = {
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "preprocessor": preprocessor,
    }

    return X, y, metadata


def build_models():
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "KNN": KNeighborsClassifier()

    }


def train_models(X, y, metadata):
    models = build_models()

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    results = []

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", metadata["preprocessor"]),
            ("model", estimator),
        ])

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=["accuracy", "roc_auc"],
            n_jobs=-1,
        )

        results.append({
            "Model": name,
            "Accuracy": scores["test_accuracy"].mean(),
            "ROC AUC": scores["test_roc_auc"].mean(),
        })

    results = pd.DataFrame(results).sort_values(
        "ROC AUC", ascending=False
    ).reset_index(drop=True)

    fitted_models = {}

    for name, estimator in models.items():
        pipeline = Pipeline([
            ("preprocessor", metadata["preprocessor"]),
            ("model", estimator),
        ])
        pipeline.fit(X, y)
        fitted_models[name] = pipeline

    best_model = results.iloc[0]["Model"]

    # A separate holdout is retained for a simple test-set sanity check.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    test_pipeline = Pipeline([
        ("preprocessor", metadata["preprocessor"]),
        ("model", build_models()[best_model]),
    ])
    test_pipeline.fit(X_train, y_train)
    test_pred = test_pipeline.predict(X_test)
    test_prob = test_pipeline.predict_proba(X_test)[:, 1]

    test_data = {
        "accuracy": accuracy_score(y_test, test_pred),
        "roc_auc": roc_auc_score(y_test, test_prob),
    }

    # Fit the preprocessing object on the full training data through each pipeline.
    # Save feature names for interpretability.
    fitted_preprocessor = fitted_models[best_model].named_steps["preprocessor"]
    try:
        feature_names = fitted_preprocessor.get_feature_names_out().tolist()
    except Exception:
        feature_names = []

    metadata["feature_names"] = feature_names

    return {
        "models": fitted_models,
        "X": X,
        "y": y,
        "metadata": metadata,
        "results": results,
        "best_model": best_model,
        "test_data": test_data,
    }


def get_prediction_frame(customer_df, model, metadata):
    """Return class prediction and churn probability for one customer."""
    prepared = add_features(customer_df)

    # The prediction form already supplies all required source columns.
    if "Churn" in prepared.columns:
        prepared = prepared.drop(columns=["Churn"])

    prediction = int(model.predict(prepared)[0])
    probability = float(model.predict_proba(prepared)[0, 1])

    return prediction, probability


def get_feature_importance(model, feature_names):
    """Return coefficients or feature importances when available."""
    estimator = model.named_steps["model"]

    if hasattr(estimator, "coef_"):
        values = estimator.coef_[0]
    elif hasattr(estimator, "feature_importances_"):
        values = estimator.feature_importances_
    else:
        return None

    n = min(len(values), len(feature_names))
    result = pd.DataFrame({
        "Feature": feature_names[:n],
        "Importance": values[:n],
    })

    return result.sort_values(
        "Importance",
        key=lambda s: s.abs(),
        ascending=False,
    ).reset_index(drop=True)
