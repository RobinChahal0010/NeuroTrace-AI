from pathlib import Path
import mne

# Project root = NeuroTrace-AI
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw"

# Search recursively inside all subdirectories
files = list(DATA_DIR.rglob("*.edf"))

print("=" * 60)
print("              NEUROTRACE EEG AUDIT")
print("=" * 60)

if not files:
    raise FileNotFoundError(
        f"No EDF files found inside:\n{DATA_DIR}"
    )

print(f"\nFound {len(files)} EEG file(s).\n")

for i, file in enumerate(files, 1):
    print(f"{i}. {file}")

# Analyze first recording
file = files[0]

print("\n" + "=" * 60)
print("             RECORDING INFORMATION")
print("=" * 60)

print(f"\nFile: {file}")

raw = mne.io.read_raw_edf(
    file,
    preload=False,
    verbose=False
)

print("\nChannels       :", len(raw.ch_names))
print("Sampling rate  :", raw.info["sfreq"], "Hz")
print("Samples        :", raw.n_times)
print("Duration       :", round(raw.times[-1], 2), "seconds")

print("\nChannel Names")
print("-" * 40)

for i, channel in enumerate(raw.ch_names, 1):
    print(f"{i:02d}. {channel}")