import os
import joblib
import pandas as pd

# =========================
# PATHS
# =========================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "exoplanet_model_final.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "dataset_1000_bls.csv"
)


# =========================
# LOAD MODEL + DATA
# =========================

print("Loading model...")

model = joblib.load(
    MODEL_PATH
)

print("Loading dataset...")

df = pd.read_csv(
    DATA_PATH
)

print(
    "Dataset shape:",
    df.shape
)

print(
    "Columns:"
)

print(
    df.columns.tolist()
)


# =========================
# FEATURES
# =========================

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
    "bls_power"
]


# =========================
# CHECK FEATURES
# =========================

missing = [
    col
    for col in features
    if col not in df.columns
]

if missing:

    print(
        "\nMissing features:"
    )

    print(
        missing
    )

    exit()


# =========================
# PREPARE DATA
# =========================

X = df[
    features
]

y = df[
    "planet"
]


# =========================
# PREDICTION
# =========================

predictions = model.predict(
    X
)

probabilities = model.predict_proba(
    X
)[:, 1]


# =========================
# RESULTS
# =========================

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

print(
    "\n=============================="
)

print(
    "VALIDATION RESULTS"
)

print(
    "=============================="
)

print(
    "\nAccuracy:",
    accuracy_score(
        y,
        predictions
    )
)

print(
    "\nROC-AUC:",
    roc_auc_score(
        y,
        probabilities
    )
)

print(
    "\nClassification Report:"
)

print(
    classification_report(
        y,
        predictions
    )
)

print(
    "\nConfusion Matrix:"
)

print(
    confusion_matrix(
        y,
        predictions
    )
)