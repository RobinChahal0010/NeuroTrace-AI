from pathlib import Path
import mne

DATA_DIR = Path("data/raw")
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("             NEUROTRACE AI")
print("          REAL EEG DATA LOADER")
print("=" * 60)

print("\nDownloading Subject 1, Run 3...")

files = mne.datasets.eegbci.load_data(
    subjects=[1],
    runs=[3],
    path=DATA_DIR,
    update_path=True,
    verbose=True
)

print("\n" + "=" * 60)
print("DOWNLOAD COMPLETE")
print("=" * 60)

for file in files:
    print(f"✓ {file}")