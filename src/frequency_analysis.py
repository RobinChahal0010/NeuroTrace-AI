from pathlib import Path

import mne
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# ============================================================
# LOAD EEG
# ============================================================

files = list(DATA_DIR.rglob("*.edf"))

if not files:
    raise FileNotFoundError("No EDF EEG file found.")

eeg_file = files[0]

print("=" * 60)
print("          NEUROTRACE FREQUENCY ANALYSIS")
print("=" * 60)

print(f"\nLoading: {eeg_file}")

raw = mne.io.read_raw_edf(
    eeg_file,
    preload=True,
    verbose=False
)


# ============================================================
# PREPROCESS
# ============================================================

print("\nPreprocessing EEG...")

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
# SELECT CHANNEL
# ============================================================

channel = "Cz.."

if channel not in raw.ch_names:
    raise ValueError(f"{channel} not found.")

signal = raw.copy().pick([channel])


# ============================================================
# POWER SPECTRAL DENSITY
# ============================================================

print(f"\nCalculating PSD for {channel}...")

spectrum = signal.compute_psd(
    method="welch",
    fmin=0.5,
    fmax=45,
    n_fft=1024,
    verbose=False
)

psd = spectrum.get_data()[0]
frequencies = spectrum.freqs


# ============================================================
# PLOT PSD
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    frequencies,
    psd,
    linewidth=1
)

plt.xlabel("Frequency (Hz)")
plt.ylabel("Power Spectral Density")
plt.title(f"NeuroTrace — EEG Power Spectrum ({channel})")

plt.grid(alpha=0.2)

plt.tight_layout()

output = REPORT_DIR / "frequency_spectrum.png"

plt.savefig(
    output,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print(f"\n✓ Spectrum saved:")
print(output)


# ============================================================
# FREQUENCY BANDS
# ============================================================

bands = {
    "Delta": (0.5, 4),
    "Theta": (4, 8),
    "Alpha": (8, 13),
    "Beta": (13, 30),
    "Gamma": (30, 45)
}


print("\n" + "=" * 60)
print("              EEG FREQUENCY BANDS")
print("=" * 60)

total_power = np.trapezoid(psd, frequencies)

band_results = {}

for name, (low, high) in bands.items():

    mask = (
        (frequencies >= low)
        & (frequencies < high)
    )

    band_power = np.trapezoid(
        psd[mask],
        frequencies[mask]
    )

    relative_power = (
        band_power / total_power
        if total_power > 0
        else 0
    )

    band_results[name] = relative_power

    print(
        f"{name:<8} "
        f"{relative_power * 100:>7.2f}%"
    )


# ============================================================
# DOMINANT BAND
# ============================================================

dominant_band = max(
    band_results,
    key=band_results.get
)

print("\nDominant band:", dominant_band)