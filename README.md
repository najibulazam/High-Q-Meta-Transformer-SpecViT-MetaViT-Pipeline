# High-Q Meta-Transformer: SpecViT & MetaViT Pipeline

This repository contains the complete deep learning and automation pipeline for predicting and inverse-designing high-Q asymmetric bound states in the continuum (qBIC) metasurfaces.

Using 1D Vision Transformers (ViT), the framework features two primary models:

1. **SpecViT (Forward Model):** Predicts the 1000-point reflection spectrum given the 5 geometric parameters of the metasurface unit cell.
2. **MetaViT (Inverse Model):** Reconstructs the exact 5 geometric parameters needed to produce a target reflection spectrum.

---

# Architecture & How It Works

Metasurface optimization traditionally relies on computationally heavy FDTD simulations. This project leverages an attention-based Transformer architecture to approximate those electromagnetic responses instantly.

## Pipeline Flow

1. **Data Automation**
   - `run_sweep.py` opens a persistent Lumerical FDTD session.
   - Loads the custom template (`RR-2026-WO results.fsp`).
   - Updates the dimensions randomly within paper-defined constraints.
   - Runs the simulation.
   - Collects the reflection spectrum (**R**).

2. **Forward Modeling (SpecViT)**
   - Learns the mapping from geometry space to spectral space.
   - Enables instant spectrum prediction without running FDTD simulations.

3. **Inverse Modeling (MetaViT)**
   - Reconstructs the geometric parameters from a desired reflection spectrum.
   - Enables rapid inverse metasurface design.

---

# Project Structure Overview

```text
high_q_meta_transformer/
│
├── config.yaml                     # Simulation ranges, sample sizes, and model hyperparameters
├── RR-2026-WO results.fsp          # Lumerical FDTD template
├── run_sweep.py                    # Automated FDTD data generation
│
├── dataset/
│   └── qBIC_spectral_data.csv      # Geometry + 1000 spectral channels
│
├── models/
│   ├── __init__.py
│   ├── specvit.py                  # Forward Transformer
│   └── metavit.py                  # Inverse Transformer
│
├── utils/
│   ├── __init__.py
│   └── data_loader.py              # Dataset preparation & scaling
│
├── train_specvit.py                # Train forward model
├── train_metavit.py                # Train inverse model
└── README.md                       # Documentation
```

---

# Getting Started & Execution Guide

Follow these steps sequentially to collect data and train both transformer models.

---

## Step 1: Automated Data Collection

Run the sweep script to automate Lumerical FDTD simulations and build the dataset.

```bash
python run_sweep.py
```

### What happens

- Establishes a connection using the Lumerical Python API (`lumapi`).
- Loads `RR-2026-WO results.fsp`.
- Randomly samples:
  - `H`
  - `Px`
  - `Py`
  - `R1`
  - `R2`
- Executes the FDTD simulation.
- Extracts the reflection spectrum from monitor **R**.
- Automatically saves checkpoints every **5 simulations** into:

```text
dataset/qBIC_spectral_data.csv
```

---

## Step 2: Train SpecViT (Forward Model)

Once dataset generation is complete, train the forward prediction model.

```bash
python train_specvit.py
```

### What happens

- Loads the generated dataset.
- Normalizes geometric parameters using `StandardScaler`.
- Saves the scaler as:

```text
saved_models/scaler_geo.pkl
```

- Trains **SpecViT** to predict the reflection spectrum.
- Saves the best-performing model (lowest validation MSE) as:

```text
saved_models/best_specvit.pth
```

---

## Step 3: Train MetaViT (Inverse Model)

Train the inverse design transformer.

```bash
python train_metavit.py
```

### What happens

- Loads the same dataset.
- Reverses the input/output relationship.
- Uses the 1000-point spectrum as input.
- Predicts the optimized geometry parameters.
- Saves the best model as:

```text
saved_models/best_metavit.pth
```

---

# Command Reference & Technical Details

| Command | Action | Output |
|----------|--------|--------|
| `python run_sweep.py` | Runs automated FDTD parameter sweeps | Generates `dataset/qBIC_spectral_data.csv` |
| `python train_specvit.py` | Trains the forward 1D Vision Transformer | Saves `saved_models/best_specvit.pth` and `saved_models/scaler_geo.pkl` |
| `python train_metavit.py` | Trains the inverse Transformer | Saves `saved_models/best_metavit.pth` |

---

# Configuration (`config.yaml`)

Most project behavior can be customized directly from `config.yaml`.

### Dataset

Adjust the total number of generated samples.

```yaml
dataset:
  num_samples: 5000
```

---

### Model Hyperparameters

Modify learning settings for SpecViT and MetaViT according to the paper or your GPU capabilities.

```yaml
specvit:
  embed_dim: 64
  num_heads: 8
  depth: 6
  dim_feedforward: 128
  epochs: 1000
  learning_rate: 0.001

metavit:
  embed_dim: 128
  num_heads: 8
  depth: 6
  dim_feedforward: 128
  epochs: 1000
  learning_rate: 0.001
```

Common parameters include:

- `learning_rate`
- `embed_dim`
- `epochs`
- `batch_size`
- `num_heads`
- `depth`
- `dim_feedforward`

---

# Complete Pipeline Summary

```text
Lumerical FDTD (.fsp)
          │
          ▼
run_sweep.py
          │
          ▼
qBIC_spectral_data.csv
          │
     ┌────┴────┐
     ▼         ▼
SpecViT     MetaViT
Forward     Inverse
Model       Model
     ▼         ▼
Spectrum   Geometry
Prediction Reconstruction
```

---

# Output Files

After completing the full pipeline, your project will generate:

```text
dataset/
└── qBIC_spectral_data.csv

saved_models/
├── best_specvit.pth
├── best_metavit.pth
└── scaler_geo.pkl
```

---

# Requirements

Typical dependencies include:

- Python 3.10+
- PyTorch
- NumPy
- Pandas
- scikit-learn
- PyYAML
- tqdm
- Lumerical FDTD
- Lumerical Python API (`lumapi`)

Install Python dependencies:

```bash
pip install -r requirements.txt
```

---

# Citation

If you use this project in academic research, please cite the corresponding publication describing the high-Q qBIC metasurface design methodology and Transformer-based inverse design framework.

---

# License

This project is intended for research and educational purposes.