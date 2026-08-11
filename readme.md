# 🧠 NeuroTrace AI

> **Real EEG Signal Analysis & Temporal Anomaly Detection**

NeuroTrace AI is a research-oriented ML system that analyzes **real EEG recordings** to identify temporally unusual patterns of neural activity. Instead of making unsupported medical diagnoses, NeuroTrace focuses on a scientifically defensible question:

> **When does an EEG signal behave differently from the learned neural activity pattern?**

## 🔬 Pipeline

Real EEG → Signal Preprocessing → 5-sec Temporal Segmentation → Frequency & Signal Features → ML Anomaly Detection → Anomaly Score → Temporal Neural Activity Map

## ⚙️ Current System

**Dataset:** PhysioNet EEG Motor Movement/Imagery Dataset (EEGMMIDB)

**Data:** Real EEG recordings

**Sampling Rate:** 160 Hz

**Channels:** 4 selected EEG channels

**Window:** 5 seconds

**Current Windows:** 25

**Features:** 39 engineered EEG features

### Signal Processing

- Band-pass filtering: 0.5–45 Hz
- 50 Hz notch filtering
- Power Spectral Density using Welch's method
- Frequency-band analysis:
  - Delta: 0.5–4 Hz
  - Theta: 4–8 Hz
  - Alpha: 8–13 Hz
  - Beta: 13–30 Hz
  - Gamma: 30–45 Hz
- Spectral entropy
- Temporal signal statistics

## 🤖 Machine Learning

NeuroTrace uses unsupervised anomaly detection rather than claiming disease classification.

### Initial Approach

**EEG Feature Vectors → Feature Scaling → Isolation Forest → Anomaly Score → Temporal Analysis**

The goal is to detect EEG segments that differ significantly from the learned signal distribution.

### Example

00:00 — 0.12  
00:05 — 0.15  
00:10 — 0.13  
...  
01:05 — 0.81 ← unusual pattern  
01:10 — 0.86 ← unusual pattern  
01:15 — 0.29

## 📁 Structure

NeuroTrace-AI/  
├── data/  
│   ├── raw/  
│   └── processed/  
├── experiments/  
├── src/  
│   ├── data_loader.py  
│   ├── preprocessing.py  
│   ├── segmentation.py  
│   ├── features.py  
│   ├── anomaly_detection.py  
│   ├── evaluation.py  
│   ├── explainability.py  
│   └── audit_eeg.py  
├── download_data.py  
├── train.py  
├── evaluate.py  
└── analyze.py

## 🛠️ Tech Stack

**Python · MNE · NumPy · SciPy · Pandas · Scikit-learn · PyWavelets · Matplotlib**

## 🚧 Roadmap

- [x] Real EEG acquisition
- [x] EEG quality audit
- [x] Signal preprocessing
- [x] Temporal segmentation
- [x] Frequency analysis
- [x] Feature extraction
- [x] Multi-subject dataset
- [x] Feature scaling & baseline models
- [x] Isolation Forest anomaly detection
- [x] Temporal anomaly visualization
- [ ] Cross-subject evaluation
- [ ] Wavelet & Hjorth features
- [ ] Cross-channel analysis
- [ ] Explainable anomaly detection
- [ ] Robustness & false-positive analysis

## ⚠️ Scientific Scope

NeuroTrace is not a medical diagnostic system. An anomaly score indicates that an EEG segment differs from patterns learned by the model; it does not imply the presence of a neurological disorder. Clinical conclusions require appropriate clinical datasets, validation, and expert interpretation.

## 🎯 Vision

NeuroTrace combines **neuroscience + signal processing + machine learning + temporal analysis** to investigate how neural signal characteristics change over time and how AI can help identify unusual EEG dynamics.

**Status:** 🚧 Active Research / Development

**Author:** Robinpreet Singh Chahal

**GitHub:** RobinChahal0010