from pathlib import Path

import mne
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"
REPORT_DIR = PROJECT_ROOT / "reports"

REPORT_DIR.mkdir(exist_ok=True)


# ============================================================
# FIND EEG FILE
# ============================================================

files = list(DATA_DIR.rglob("*.edf"))

if not files:
    raise FileNotFoundError(
        f"No EDF files found inside {DATA_DIR}"
    )

eeg_file = files[0]

print("=" * 60)
print("             NEUROTRACE EEG VISUALIZER")
print("=" * 60)

print(f"\nLoading: {eeg_file}")


# ============================================================
# LOAD EEG
# ============================================================

raw = mne.io.read_raw_edf(
    eeg_file,
    preload=True,
    verbose=False
)

sampling_rate = raw.info["sfreq"]

print("\nRecording")
print("-" * 40)
print(f"Channels       : {len(raw.ch_names)}")
print(f"Sampling rate  : {sampling_rate} Hz")
print(f"Duration       : {raw.times[-1]:.2f} seconds")


# ============================================================
# SELECT CHANNELS
# ============================================================

channels = [
    "C3..",
    "Cz..",
    "C4..",
    "Fz.."
]

available_channels = [
    channel
    for channel in channels
    if channel in raw.ch_names
]

if not available_channels:
    raise RuntimeError("Requested EEG channels were not found.")


# ============================================================
# EXTRACT FIRST 10 SECONDS
# ============================================================

duration = 10

eeg = raw.copy().pick(available_channels)

data, times = eeg.get_data(
    start=0,
    stop=int(duration * sampling_rate),
    return_times=True
)

# Convert Volts → microvolts
data *= 1_000_000


# ============================================================
# PLOT
# ============================================================

plt.figure(figsize=(14, 8))

offset = 150

for index, channel in enumerate(available_channels):

    signal = data[index]

    plt.plot(
        times,
        signal + index * offset,
        linewidth=0.8,
        label=channel
    )


plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude (µV)")
plt.title("NeuroTrace — Raw EEG Signal")

plt.legend()
plt.grid(alpha=0.2)

plt.tight_layout()


# ============================================================
# SAVE
# ============================================================

output_file = REPORT_DIR / "raw_eeg.png"

plt.savefig(
    output_file,
    dpi=150,
    bbox_inches="tight"
)

plt.show()

print(f"\n✓ Visualization saved:")
print(output_file)