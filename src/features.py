from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import entropy


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

WINDOW_SECONDS = 5


# ============================================================
# FIND EEG
# ============================================================

files = list(DATA_DIR.rglob("*.edf"))

if not files:
    raise FileNotFoundError("No EDF EEG file found.")

eeg_file = files[0]

print("=" * 60)
print("          NEUROTRACE EEG FEATURE EXTRACTION")
print("=" * 60)

print(f"\nLoading: {eeg_file}")


# ============================================================
# LOAD
# ============================================================

raw = mne.io.read_raw_edf(
    eeg_file,
    preload=True,
    verbose=False
)

# Preprocessing
raw.filter(
    l_freq=0.5,
    h_freq=45,
    verbose=False
)

raw.notch_filter(
    freqs=50,
    verbose=False
)


# ============================================================
# SELECT CHANNELS
# ============================================================

channels = [
    "C3..",
    "Cz..",
    "C4..",
    "Fz.."
]

channels = [
    ch for ch in channels
    if ch in raw.ch_names
]

eeg = raw.copy().pick(channels)

data = eeg.get_data()

sampling_rate = int(raw.info["sfreq"])

total_samples = data.shape[1]

window_samples = WINDOW_SECONDS * sampling_rate

number_of_windows = total_samples // window_samples

print(f"\nChannels         : {len(channels)}")
print(f"Sampling rate    : {sampling_rate} Hz")
print(f"Window size      : {WINDOW_SECONDS} sec")
print(f"Number of windows: {number_of_windows}")


# ============================================================
# EEG BANDS
# ============================================================

bands = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 13),
    "beta": (13, 30),
    "gamma": (30, 45)
}


# ============================================================
# FEATURE EXTRACTION
# ============================================================

rows = []


for window_index in range(number_of_windows):

    start = window_index * window_samples
    end = start + window_samples

    window = data[:, start:end]

    row = {
        "window": window_index,
        "start_time": start / sampling_rate,
        "end_time": end / sampling_rate
    }

    # --------------------------------------------------------
    # CHANNEL FEATURES
    # --------------------------------------------------------

    for channel_index, channel in enumerate(channels):

        signal = window[channel_index]

        # Convert to microvolts
        signal_uv = signal * 1_000_000

        prefix = channel.replace(".", "")

        # Time-domain features
        row[f"{prefix}_mean"] = np.mean(signal_uv)
        row[f"{prefix}_std"] = np.std(signal_uv)
        row[f"{prefix}_rms"] = np.sqrt(
            np.mean(signal_uv ** 2)
        )

        # ----------------------------------------------------
        # POWER SPECTRAL DENSITY
        # ----------------------------------------------------

        frequencies, psd = welch(
            signal,
            fs=sampling_rate,
            nperseg=min(
                256,
                len(signal)
            )
        )

        total_power = np.trapezoid(
            psd,
            frequencies
        )

        # Frequency band power
        for band_name, (low, high) in bands.items():

            mask = (
                (frequencies >= low)
                & (frequencies < high)
            )

            power = np.trapezoid(
                psd[mask],
                frequencies[mask]
            )

            relative_power = (
                power / total_power
                if total_power > 0
                else 0
            )

            row[
                f"{prefix}_{band_name}_power"
            ] = relative_power

        # ----------------------------------------------------
        # SPECTRAL ENTROPY
        # ----------------------------------------------------

        psd_positive = psd + 1e-12

        probability = (
            psd_positive /
            np.sum(psd_positive)
        )

        spectral_entropy = entropy(
            probability
        )

        row[
            f"{prefix}_spectral_entropy"
        ] = spectral_entropy

    rows.append(row)


# ============================================================
# CREATE FEATURE MATRIX
# ============================================================

features = pd.DataFrame(rows)

output_file = OUTPUT_DIR / "eeg_features.csv"

features.to_csv(
    output_file,
    index=False
)


# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("FEATURE EXTRACTION COMPLETE")
print("=" * 60)

print(f"\nFeature matrix shape: {features.shape}")

print(f"\nSaved to:")
print(output_file)

print("\nPreview:")
print(features.head())