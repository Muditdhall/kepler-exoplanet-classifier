import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

# =========================
# PATHS
# =========================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "dataset_1000_bls.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "exoplanet_model_final.pkl"
)

# =========================
# LOAD DATA
# =========================

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)

features = [
    "mean_flux",
    "std_flux",
    "min_flux",
    "max_flux",
    "median_flux",
    "skewness",
    "kurtosis",
    "depth",
    "snr",
    "period",
    "transit_duration",
    "bls_power",
]

X = df[features]
y = df["planet"]

# =========================
# TRAIN-TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("Training samples:", len(X_train))
print("Testing samples :", len(X_test))

# =========================
# TRAIN MODEL
# =========================

model = RandomForestClassifier(
    n_estimators=500,
    max_depth=None,
    min_samples_split=5,
    min_samples_leaf=2,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1,
)

print("\nTraining model...")

model.fit(X_train, y_train)

# =========================
# TEST MODEL
# =========================

predictions = model.predict(X_test)

probabilities = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(
    y_test,
    predictions,
)

roc_auc = roc_auc_score(
    y_test,
    probabilities,
)

print("\n==============================")
print("TEST SET RESULTS")
print("==============================")

print("\nAccuracy:", accuracy)
print("ROC-AUC:", roc_auc)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions,
    )
)

# =========================
# FEATURE IMPORTANCE
# =========================

importance_df = pd.DataFrame(
    {
        "feature": features,
        "importance": model.feature_importances_,
    }
).sort_values(
    by="importance",
    ascending=False,
)

print("\nFeature Importance:")
print(importance_df.to_string(index=False))

# =========================
# SAVE MODEL
# =========================

os.makedirs(
    os.path.dirname(MODEL_PATH),
    exist_ok=True,
)

joblib.dump(
    model,
    MODEL_PATH,
)

print("\nModel saved to:")
print(MODEL_PATH)