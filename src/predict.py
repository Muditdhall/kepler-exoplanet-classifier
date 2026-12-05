import argparse
import os
from lightkurve.periodogram import BoxLeastSquaresPeriodogram
import sys
import warnings

import joblib
import lightkurve as lk
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "exoplanet_model_final.pkl",
)

OUTPUTS_ROOT = os.path.join(
    BASE_DIR,
    "outputs",
)


# ============================================================
# MODEL FEATURES
# These must remain in the same order used during training.
# ============================================================

FEATURES = [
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


# ============================================================
# SETTINGS
# ============================================================

MIN_PERIOD = 0.5
MAX_PERIOD = 20.0
PERIOD_SAMPLES = 10000

# Avoid displaying less-important Lightkurve warnings.
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def quantity_to_float(value) -> float:
    """Convert an Astropy Quantity or ordinary number to float."""

    if hasattr(value, "value"):
        value = value.value

    array = np.asarray(value)

    if array.size == 0:
        raise ValueError("Could not convert an empty value to float.")

    return float(array.reshape(-1)[0])


def create_output_directory(kic_id: int) -> str:
    """Create a separate output directory for one KIC target."""

    output_dir = os.path.join(
        OUTPUTS_ROOT,
        str(kic_id),
    )

    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    return output_dir


def load_model():
    """Load the saved Random Forest model."""

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "\nModel file was not found:\n"
            f"{MODEL_PATH}\n\n"
            "Run this command first:\n"
            "python src/train_model.py"
        )

    print("Loading model...")

    return joblib.load(MODEL_PATH)


def download_light_curve(kic_id: int):
    """Download, process and combine Kepler long-cadence quarters."""

    print(f"Searching Kepler observations for KIC {kic_id}...")

    search_result = lk.search_lightcurve(
        f"KIC {kic_id}",
        mission="Kepler",
        author="Kepler",
        exptime=1800,
    )

    if len(search_result) == 0:
        raise RuntimeError(
            f"No Kepler long-cadence light curves found for KIC {kic_id}."
        )

    print(
        f"Found {len(search_result)} long-cadence "
        "Kepler observation(s)."
    )

    print("Downloading available quarters...")

    collection = search_result.download_all(
        quality_bitmask="default"
    )

    if collection is None or len(collection) == 0:
        raise RuntimeError(
            f"Could not download light curves for KIC {kic_id}."
        )

    processed_quarters = []

    for index, quarter in enumerate(collection, start=1):
        print(
            f"Processing quarter {index}/{len(collection)}..."
        )

        try:
            cleaned_quarter = quarter.remove_nans()

            if len(cleaned_quarter) < 100:
                print("Skipping quarter: too few valid points.")
                continue

            # Remove only strong upward spikes.
            # Transit dips below the median are preserved.
            cleaned_quarter = cleaned_quarter.remove_outliers(
                sigma_lower=float("inf"),
                sigma_upper=5,
            )

            cleaned_quarter = cleaned_quarter.flatten(
                window_length=401,
                polyorder=2,
                break_tolerance=5,
                niters=1,
                sigma=5,
            )

            cleaned_quarter = cleaned_quarter.normalize()
            cleaned_quarter = cleaned_quarter.remove_nans()

            if len(cleaned_quarter) >= 100:
                processed_quarters.append(cleaned_quarter)

        except Exception as error:
            print(
                f"Quarter {index} skipped because: {error}"
            )

    if len(processed_quarters) == 0:
        raise RuntimeError(
            "None of the downloaded quarters could be processed."
        )

    print(
        f"Stitching {len(processed_quarters)} "
        "processed quarter(s)..."
    )

    stitched_light_curve = lk.LightCurveCollection(
        processed_quarters
    ).stitch()

    return stitched_light_curve

def clean_light_curve(light_curve):
    """Perform final cleaning after stitching processed quarters."""

    print("Performing final light-curve cleaning...")

    cleaned = light_curve.remove_nans()

    flux = np.asarray(
        cleaned.flux.value,
        dtype=float,
    )

    finite_mask = np.isfinite(flux)
    cleaned = cleaned[finite_mask]

    if len(cleaned) < 100:
        raise RuntimeError(
            "Too few valid light-curve points remain for analysis."
        )

    print(
        f"Final light curve contains {len(cleaned)} data points."
    )

    return cleaned


def calculate_statistical_features(light_curve) -> dict:
    """Calculate the statistical features used by the classifier."""

    flux = np.asarray(
        light_curve.flux.value,
        dtype=float,
    )

    flux = flux[np.isfinite(flux)]

    if flux.size == 0:
        raise RuntimeError(
            "The cleaned light curve contains no valid flux values."
        )

    flux_series = pd.Series(flux)

    mean_flux = float(np.mean(flux))
    std_flux = float(np.std(flux))
    min_flux = float(np.min(flux))
    max_flux = float(np.max(flux))
    median_flux = float(np.median(flux))

    skewness = float(flux_series.skew())
    kurtosis = float(flux_series.kurtosis())

    # For a normalized light curve, a transit appears below flux = 1.
    depth = max(
        0.0,
        median_flux - min_flux,
    )

    if std_flux > 0:
        snr = depth / std_flux
    else:
        snr = 0.0

    values = {
        "mean_flux": mean_flux,
        "std_flux": std_flux,
        "min_flux": min_flux,
        "max_flux": max_flux,
        "median_flux": median_flux,
        "skewness": skewness,
        "kurtosis": kurtosis,
        "depth": depth,
        "snr": snr,
    }

    # Replace unexpected NaN/inf values safely.
    for feature_name, feature_value in values.items():
        if not np.isfinite(feature_value):
            values[feature_name] = 0.0

    return values


def run_bls(light_curve):
    """Run BLS using a controlled period grid."""

    print(
        f"Running BLS search from {MIN_PERIOD} "
        f"to {MAX_PERIOD} days..."
    )

    print(
        f"Testing {PERIOD_SAMPLES} candidate periods..."
    )

    period_grid = np.linspace(
        MIN_PERIOD,
        MAX_PERIOD,
        PERIOD_SAMPLES,
    )

    duration_grid = np.array([
        0.05,
        0.10,
        0.15,
        0.20,
        0.25,
        0.33,
    ])

    print(f"Requested period-grid size: {len(period_grid)}")

    periodogram = BoxLeastSquaresPeriodogram.from_lightcurve(
    light_curve,
    period=period_grid,
    duration=duration_grid,
    )

    
    print(f"Actual periodogram size: {len(periodogram.period)}")

    best_period = quantity_to_float(
        periodogram.period_at_max_power
    )

    transit_duration = quantity_to_float(
        periodogram.duration_at_max_power
    )

    transit_time = quantity_to_float(
        periodogram.transit_time_at_max_power
    )

    bls_power = quantity_to_float(
        periodogram.max_power
    )

    period_step = (
        MAX_PERIOD - MIN_PERIOD
    ) / (PERIOD_SAMPLES - 1)

    boundary_warning = (
        abs(best_period - MIN_PERIOD) <= period_step
        or abs(best_period - MAX_PERIOD) <= period_step
    )

    return {
        "periodogram": periodogram,
        "period": best_period,
        "transit_duration": transit_duration,
        "transit_time": transit_time,
        "bls_power": bls_power,
        "boundary_warning": boundary_warning,
    }


def make_prediction(
    model,
    statistical_features: dict,
    bls_results: dict,
) -> dict:
    """Create the model input and calculate class probabilities."""

    model_features = {
        **statistical_features,
        "period": bls_results["period"],
        "transit_duration": bls_results["transit_duration"],
        "bls_power": bls_results["bls_power"],
    }

    feature_frame = pd.DataFrame(
        [[model_features[name] for name in FEATURES]],
        columns=FEATURES,
    )

    predicted_class = int(
        model.predict(feature_frame)[0]
    )

    class_probabilities = model.predict_proba(
        feature_frame
    )[0]

    class_labels = list(model.classes_)

    if 1 in class_labels:
        planet_index = class_labels.index(1)
        planet_probability = float(
            class_probabilities[planet_index]
        )
    else:
        planet_probability = 0.0

    if 0 in class_labels:
        false_positive_index = class_labels.index(0)
        false_positive_probability = float(
            class_probabilities[false_positive_index]
        )
    else:
        false_positive_probability = 1.0 - planet_probability

    if predicted_class == 1:
        prediction_text = "LIKELY EXOPLANET"
    else:
        prediction_text = "LIKELY FALSE POSITIVE"

    return {
        "prediction_class": predicted_class,
        "prediction_text": prediction_text,
        "planet_probability": planet_probability * 100,
        "false_positive_probability":
            false_positive_probability * 100,
        "feature_frame": feature_frame,
    }


# ============================================================
# PLOTTING
# ============================================================

def save_light_curve_plot(
    light_curve,
    kic_id: int,
    output_dir: str,
):
    """Save the cleaned light curve."""

    time = np.asarray(
        light_curve.time.value,
        dtype=float,
    )
    flux = np.asarray(
        light_curve.flux.value,
        dtype=float,
    )

    plt.figure(figsize=(12, 5))

    plt.scatter(
        time,
        flux,
        s=2,
        alpha=0.7,
    )

    plt.xlabel("Time (days)")
    plt.ylabel("Normalized Flux")
    plt.title(
        f"Cleaned Kepler Light Curve — KIC {kic_id}"
    )

    plt.grid(
        alpha=0.25,
    )

    plt.tight_layout()

    path = os.path.join(
        output_dir,
        "light_curve.png",
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return path


def save_periodogram_plot(
    periodogram,
    best_period: float,
    kic_id: int,
    output_dir: str,
):
    """Save the BLS periodogram."""

    periods = np.asarray(
        periodogram.period.value,
        dtype=float,
    )

    powers = np.asarray(
        periodogram.power.value,
        dtype=float,
    )

    plt.figure(figsize=(12, 5))

    plt.plot(
        periods,
        powers,
        linewidth=1,
    )

    plt.axvline(
        best_period,
        linestyle="--",
        linewidth=1.5,
        label=f"Best period: {best_period:.4f} days",
    )

    plt.xlabel("Trial Period (days)")
    plt.ylabel("BLS Power")
    plt.title(
        f"BLS Periodogram — KIC {kic_id}"
    )

    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()

    path = os.path.join(
        output_dir,
        "periodogram.png",
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return path


def save_folded_light_curve_plot(
    light_curve,
    best_period: float,
    transit_time: float,
    kic_id: int,
    output_dir: str,
):
    """Fold the light curve using the BLS period and save the plot."""

    try:
        folded_light_curve = light_curve.fold(
            period=best_period,
            epoch_time=transit_time,
        )
    except Exception:
        folded_light_curve = light_curve.fold(
            period=best_period,
        )

    phase = np.asarray(
        folded_light_curve.phase.value,
        dtype=float,
    )

    flux = np.asarray(
        folded_light_curve.flux.value,
        dtype=float,
    )

    finite_mask = (
        np.isfinite(phase)
        & np.isfinite(flux)
    )

    phase = phase[finite_mask]
    flux = flux[finite_mask]

    sort_order = np.argsort(phase)

    phase = phase[sort_order]
    flux = flux[sort_order]

    plt.figure(figsize=(10, 5))

    plt.scatter(
        phase,
        flux,
        s=4,
        alpha=0.55,
    )

    plt.xlabel("Orbital Phase")
    plt.ylabel("Normalized Flux")
    plt.title(
        f"Phase-Folded Light Curve — KIC {kic_id}\n"
        f"Period = {best_period:.4f} days"
    )

    plt.grid(alpha=0.25)
    plt.tight_layout()

    path = os.path.join(
        output_dir,
        "folded_light_curve.png",
    )

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight",
    )

    plt.close()

    return path


# ============================================================
# REPORT
# ============================================================

def create_report(
    kic_id: int,
    prediction_results: dict,
    statistical_features: dict,
    bls_results: dict,
    output_dir: str,
) -> str:
    """Create and save a human-readable prediction report."""

    boundary_message = "No"

    if bls_results["boundary_warning"]:
        boundary_message = (
            "Yes — the detected period is at a search boundary "
            "and may be unreliable"
        )

    report = f"""
============================================================
                  EXOPLANET DETECTION REPORT
============================================================

KIC ID                     : {kic_id}

Prediction                 : {prediction_results["prediction_text"]}
Planet probability         : {prediction_results["planet_probability"]:.2f} %
False-positive probability : {prediction_results["false_positive_probability"]:.2f} %

------------------------- BLS RESULTS ------------------------

Best BLS period            : {bls_results["period"]:.4f} days
Transit duration           : {bls_results["transit_duration"]:.4f} days
Transit time               : {bls_results["transit_time"]:.4f}
BLS power                  : {bls_results["bls_power"]:.6f}
Boundary-period warning    : {boundary_message}

---------------------- LIGHT-CURVE FEATURES ------------------

Mean flux                  : {statistical_features["mean_flux"]:.8f}
Flux standard deviation    : {statistical_features["std_flux"]:.8f}
Minimum flux               : {statistical_features["min_flux"]:.8f}
Maximum flux               : {statistical_features["max_flux"]:.8f}
Median flux                : {statistical_features["median_flux"]:.8f}
Skewness                   : {statistical_features["skewness"]:.6f}
Kurtosis                   : {statistical_features["kurtosis"]:.6f}
Estimated transit depth    : {statistical_features["depth"]:.8f}
Estimated SNR              : {statistical_features["snr"]:.4f}

--------------------------- NOTICE ---------------------------

This result is produced by a machine-learning screening
pipeline. It is not a scientific confirmation of an exoplanet.

Current held-out test performance of the model:
Accuracy approximately 62.2%
ROC-AUC approximately 0.677

Outputs saved in:
{output_dir}

============================================================
""".strip()

    report_path = os.path.join(
        output_dir,
        "report.txt",
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    return report


# ============================================================
# MAIN PREDICTION PIPELINE
# ============================================================

def predict_star(kic_id: int):
    """Run the complete prediction pipeline for one KIC target."""

    print("\n" + "=" * 60)
    print("KEPLER EXOPLANET DETECTION PIPELINE")
    print("=" * 60)

    output_dir = create_output_directory(
        kic_id
    )

    model = load_model()

    raw_light_curve = download_light_curve(
        kic_id
    )

    cleaned_light_curve = clean_light_curve(
        raw_light_curve
    )

    statistical_features = calculate_statistical_features(
        cleaned_light_curve
    )

    bls_results = run_bls(
        cleaned_light_curve
    )

    prediction_results = make_prediction(
        model,
        statistical_features,
        bls_results,
    )

    print("Saving output plots...")

    save_light_curve_plot(
        cleaned_light_curve,
        kic_id,
        output_dir,
    )

    save_periodogram_plot(
        bls_results["periodogram"],
        bls_results["period"],
        kic_id,
        output_dir,
    )

    save_folded_light_curve_plot(
        cleaned_light_curve,
        bls_results["period"],
        bls_results["transit_time"],
        kic_id,
        output_dir,
    )

    report = create_report(
        kic_id,
        prediction_results,
        statistical_features,
        bls_results,
        output_dir,
    )

    print("\n" + report)

    print("\nFiles created:")

    print(
        os.path.join(
            output_dir,
            "light_curve.png",
        )
    )

    print(
        os.path.join(
            output_dir,
            "periodogram.png",
        )
    )

    print(
        os.path.join(
            output_dir,
            "folded_light_curve.png",
        )
    )

    print(
        os.path.join(
            output_dir,
            "report.txt",
        )
    )

    return prediction_results


# ============================================================
# COMMAND-LINE INTERFACE
# ============================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Download and analyse a Kepler light curve "
            "using a trained exoplanet classifier."
        )
    )

    parser.add_argument(
        "kic_id",
        type=int,
        help="Kepler Input Catalog ID",
    )

    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_arguments()

    try:
        predict_star(
            arguments.kic_id
        )

    except KeyboardInterrupt:
        print("\nOperation cancelled by the user.")
        sys.exit(1)

    except Exception as error:
        print("\nPrediction failed.")
        print("Reason:", error)
        sys.exit(1)