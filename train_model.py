import os
import time
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from xgboost import XGBClassifier

RANDOM_STATE = 42

DATA_PATH = "Data/bank-additional/bank-additional-full.csv"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "bank_subscription_model.joblib")

CAT_COLS = [
    "job", "marital", "education", "default", "housing",
    "loan", "contact", "month", "day_of_week", "poutcome"
]

NUM_COLS = [
    "age", "campaign", "pdays", "previous", "never_contacted"
]


def prepare_features(data):
    X = data[[
        "age", "campaign", "pdays", "previous"
    ] + CAT_COLS].copy()

    X["never_contacted"] = (X["pdays"] == 999).astype(int)
    X["pdays"] = X["pdays"].where(X["pdays"] != 999, 0)
    X["campaign"] = X["campaign"].clip(upper=10)

    return X[NUM_COLS + CAT_COLS]


def build_pipeline():
    preprocessing = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS)
    ])

    classifier = XGBClassifier(
        n_estimators=250,
        learning_rate=0.05,
        max_depth=3,
        min_child_weight=10,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=5.5,
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE
    )

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", classifier)
    ])


def main():
    start = time.time()

    print("Loading dataset...")
    df = pd.read_csv(DATA_PATH, sep=";")
    df = df.drop_duplicates().reset_index(drop=True)

    X = prepare_features(df)
    y = (df["y"] == "yes").astype(int)

    print("Dataset shape:", df.shape)
    print("Features:", X.shape[1])
    print("Training calibrated XGBoost model...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    evaluation_model = CalibratedClassifierCV(
        estimator=build_pipeline(),
        method="sigmoid",
        cv=cv,
        n_jobs=1
    )

    evaluation_model.fit(X_train, y_train)

    probabilities = evaluation_model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    metrics = {
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "brier_score": float(brier_score_loss(y_test, probabilities)),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "test_rows": int(len(y_test)),
        "positive_rate": float(y_test.mean())
    }

    print("\nEvaluation results:")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nTraining final model on complete dataset...")
    final_model = CalibratedClassifierCV(
        estimator=build_pipeline(),
        method="sigmoid",
        cv=cv,
        n_jobs=1
    )
    final_model.fit(X, y)

    os.makedirs(MODEL_DIR, exist_ok=True)

    bundle = {
        "model": final_model,
        "metrics": metrics,
        "feature_columns": NUM_COLS + CAT_COLS,
        "model_name": "Calibrated XGBoost - No Duration",
        "training_rows": int(len(df))
    }

    joblib.dump(bundle, MODEL_PATH)

    print("\nModel saved successfully:", MODEL_PATH)
    print("Training rows:", len(df))
    print("Total time:", round(time.time() - start, 2), "seconds")


if __name__ == "__main__":
    main()
