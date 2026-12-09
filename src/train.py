import os
import json
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score

RAW_SENSORS = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "vibration_mm_s",
    "tool_wear_min",
]

FEATURES = RAW_SENSORS + ["temp_delta_k", "vib_rolling_mean"]

def generate_historical_data(filepath: str = "data/historical_sensor_data.csv", rows: int = 5000):
    os.makedirs("data", exist_ok=True)
    np.random.seed(42)

    df = pd.DataFrame({
        "air_temp_k": np.random.normal(298.5, 2.0, rows),
        "process_temp_k": np.random.normal(308.8, 2.5, rows),
        "rotational_speed_rpm": np.random.normal(1500, 125, rows),
        "torque_nm": np.random.normal(40.0, 9.0, rows),
        "vibration_mm_s": np.random.normal(2.5, 0.85, rows),
        "tool_wear_min": np.random.randint(0, 250, rows),
    })

    # Inject 3% missing values into historical data to train robust imputation
    mask = np.random.random(df.shape) < 0.03
    df = df.mask(mask)

    # Feature engineering
    df["temp_delta_k"] = (df["process_temp_k"] - df["air_temp_k"]).fillna(10.3)
    df["vib_rolling_mean"] = df["vibration_mm_s"].rolling(5, min_periods=1).mean().fillna(2.5)

    # Ground-truth label: 1 = Equipment fails within next 24 hours
    hazard = (
        (df["vib_rolling_mean"] > 3.6).astype(int) * 2.0
        + (df["torque_nm"].fillna(40) > 52).astype(int) * 1.8
        + (df["temp_delta_k"] > 12.2).astype(int) * 1.5
        + (df["tool_wear_min"].fillna(100) > 210).astype(int) * 1.5
        + np.random.normal(0, 0.4, rows)
    )
    df["failure_within_24h"] = (hazard >= 3.0).astype(int)
    df.to_csv(filepath, index=False)
    return df

def train_and_export():
    os.makedirs("models", exist_ok=True)
    df = generate_historical_data()

    X = df[FEATURES]
    y = df["failure_within_24h"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pos_weight = (y_train == 0).sum() / max(1, (y_train == 1).sum())

    pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("classifier", XGBClassifier(
            n_estimators=150,
            max_depth=4,
            learning_rate=0.08,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    print("\n--- XGBoost 24-Hour Failure Prediction Evaluation ---")
    print(classification_report(y_test, preds))
    print(f"ROC-AUC Score: {roc_auc_score(y_test, probs):.4f}\n")

    joblib.dump(pipeline, "models/xgb_model.pkl")

    # Save baseline mean & std for live Z-score sensor drift detection
    stats = {
        col: {"mean": float(df[col].mean()), "std": float(df[col].std() + 1e-6)}
        for col in RAW_SENSORS
    }
    with open("models/baseline_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    print("Saved model to models/xgb_model.pkl and baseline stats to models/baseline_stats.json")

if __name__ == "__main__":
    train_and_export()
