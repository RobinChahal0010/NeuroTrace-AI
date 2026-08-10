from pathlib import Path

import mne
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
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
print("          NEUROTRACE EEG PREPROCESSING")
print("=" * 60)

print(f"\nFile: {eeg_file}")

raw = mne.io.read_raw_edf(
    eeg_file,
    preload=True,
    verbose=False
)

print(f"Channels      : {len(raw.ch_names)}")
print(f"Sampling rate : {raw.info['sfreq']} Hz")
print(f"Duration      : {raw.times[-1]:.2f} sec")


# ============================================================
# SELECT CHANNELS
# ============================================================

channels = [
    "C3..",
    "Cz..",
    "C4..",
    "Fz.."
]

available = [
    ch for ch in channels
    if ch in raw.ch_names
]

eeg = raw.copy().pick(available)


# ============================================================
# EXTRACT RAW SIGNAL
# ============================================================

duration = 10

raw_segment = eeg.copy().crop(
    tmin=0,
    tmax=duration
)

raw_data = raw_segment.get_data() * 1e6
times = raw_segment.times


# ============================================================
# PREPROCESSING
# ============================================================

print("\nApplying band-pass filter...")
print("0.5 Hz → 45 Hz")

filtered = eeg.copy().filter(
    l_freq=0.5,
    h_freq=45.0,
    verbose=False
)

print("Applying 50 Hz notch filter...")

filtered.notch_filter(
    freqs=50,
    verbose=False
)


# ============================================================
# EXTRACT CLEAN SIGNAL
# ============================================================

clean_segment = filtered.copy().crop(
    tmin=0,
    tmax=duration
)

clean_data = clean_segment.get_data() * 1e6


# ============================================================
# VISUAL COMPARISON
# ============================================================

fig, axes = plt.subplots(
    len(available),
    1,
    figsize=(14, 10),
    sharex=True
)

offset = 150

for i, channel in enumerate(available):

    axes[i].plot(
        times,
        raw_data[i] + offset,
        linewidth=0.7,
        label="Raw"
    )

    axes[i].plot(
        times,
        clean_data[i],
        linewidth=0.7,
        label="Filtered"
    )

    axes[i].set_ylabel(channel)
    axes[i].legend(loc="upper right")


axes[-1].set_xlabel("Time (seconds)")

fig.suptitle(
    "NeuroTrace — Raw vs Preprocessed EEG",
    fontsize=14
)

plt.tight_layout()

output = REPORT_DIR / "preprocessing_comparison.png"

plt.savefig(
    output,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print(f"\n✓ Comparison saved to:")
print(output)