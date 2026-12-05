# Kepler Exoplanet Transit Detection

This project screens Kepler light curves for signals consistent with an exoplanet transit. Given a Kepler Input Catalog (KIC) ID, it downloads the star's observations, looks for repeating dips in brightness, and uses a Random Forest to score the signal. The output includes a text report and plots you can inspect.

The demo runs end to end in Google Colab. The original model is the baseline, and its replacement is pending reconstruction of the training features.

## How it works

1. **Download and clean.** Fetch the available Kepler long-cadence light curves with Lightkurve. Detrend and normalize each usable quarter, then stitch the quarters together.
2. **Search for repeating dips.** Use Box Least Squares (BLS) to test 10,000 periods between 0.5 and 20 days and identify the strongest candidate.
3. **Score the signal.** Pass 12 features to a Random Forest. These include flux statistics, estimated depth and signal-to-noise ratio, and three BLS measurements.
4. **Inspect the result.** Review the cleaned light curve, the BLS periodogram, and the phase-folded light curve alongside the classifier score. A strong candidate needs further vetting before it can be treated as a confirmed planet.

## Run the demo in Google Colab

Put `exoplanet-demo.zip` in **My Drive → Exoplanet_Project**. In a new Colab notebook, run these cells in order.

```python
from google.colab import drive
drive.mount("/content/drive")

!unzip -o "/content/drive/MyDrive/Exoplanet_Project/exoplanet-demo.zip" -d /content/exoplanet-demo
%cd /content/exoplanet-demo
%pip install -r requirements.txt
```

```python
!python -u run.py 11446443
```

The demo requires internet access to fetch Kepler observations. It writes four files under `outputs/11446443/`.

| File | Contents |
|---|---|
| `light_curve.png` | Cleaned brightness measurements across the observation span |
| `periodogram.png` | BLS power across the trial periods |
| `folded_light_curve.png` | Brightness measurements aligned to the selected period |
| `report.txt` | Selected period, feature values, and classifier score |

Copy outputs you want to keep to Google Drive before ending the Colab session.

## Baseline and known limitations

A stratified 80/20 split with random seed 42 held out **193 stars** from the original 963-row feature CSV. Rerunning the original Random Forest settings with scikit-learn 1.8.0 produced **62.2% accuracy** and **0.663 ROC-AUC**. These are retrospective scores on the original feature table. They do not measure performance on features produced by the live pipeline. The current demo report prints older, hard-coded evaluation figures.

| KIC 11446443 demo | Result |
|---|---:|
| Catalog orbital period for TrES-2 b | 2.4706 days |
| Period selected by the demo | 1.2352 days |
| Baseline planet score | 27.72% |
| Baseline classification | Likely false positive |

The selected period is close to half the catalog period, and the baseline classifier missed this confirmed planet. The catalog identification and period come from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/overview/TrES-2).

## Training data and rebuild

The original `dataset_1000_bls.csv` contains 963 unique Kepler stars with binary labels in the `planet` column. Every stored period was either 0.5 or 20 days. Its depth feature also used a different calculation from the live pipeline.

The rebuild uses the original star IDs and labels, then computes features with the same functions as the live demo. All 10 pilot stars produced periods inside the search range. Progress is saved to `dataset_1000_bls_rebuilt.csv` in Google Drive. After the rebuild, the new model can be compared with the baseline using the same held-out KIC IDs. Rebuilt-model results are pending.

## Project files

| Path | Role |
|---|---|
| `run.py` | Command-line entry point for a single KIC ID |
| `src/predict.py` | Light-curve processing, BLS search, scoring, and output generation |
| `src/train_model.py` | Baseline Random Forest training from a feature CSV |
| `models/exoplanet_model_final.pkl` | Saved baseline model used by the demo |
| `requirements.txt` | Python dependencies |
