# utils/data_loader.py
import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import yaml

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

class MetasurfaceDataset(Dataset):
    def __init__(self, geometries, spectra):
        self.geometries = torch.tensor(geometries, dtype=torch.float32)
        self.spectra    = torch.tensor(spectra,    dtype=torch.float32)

    def __len__(self):
        return len(self.geometries)

    def __getitem__(self, idx):
        return self.geometries[idx], self.spectra[idx]

def get_meta_loaders():
    csv_path = config.get('dataset', {}).get('output_csv', 'dataset/qBIC_spectral_data.csv')

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"❌ {csv_path} not found! Run 'run_sweep.py' first.")

    df = pd.read_csv(csv_path)
    print(f"📂 Loaded CSV: {len(df)} samples, {len(df.columns)} columns")

    geo_cols  = ["H_um", "Px_um", "Py_um", "R1_um", "R2_um"]
    spec_cols = sorted(
        [col for col in df.columns if col.startswith("r_")],
        key=lambda x: int(x.split("_")[1])   # r_0, r_1, ..., r_999 ক্রমে
    )

    print(f"   🔹 Geometry columns : {len(geo_cols)}")
    print(f"   🔹 Spectrum columns : {len(spec_cols)}")

    X_geo  = df[geo_cols].values
    Y_spec = df[spec_cols].values

    test_size  = config.get('dataset', {}).get('test_size',  0.20)
    batch_size = config.get('dataset', {}).get('batch_size', 64)

    X_train_geo, X_val_geo, Y_train_spec, Y_val_spec = train_test_split(
        X_geo, Y_spec, test_size=test_size, random_state=42
    )

    scaler_geo = StandardScaler()
    X_train_geo = scaler_geo.fit_transform(X_train_geo)
    X_val_geo   = scaler_geo.transform(X_val_geo)

    train_dataset = MetasurfaceDataset(X_train_geo, Y_train_spec)
    val_dataset   = MetasurfaceDataset(X_val_geo,   Y_val_spec)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,  num_workers=0)
    val_loader   = DataLoader(val_dataset,   batch_size=batch_size, shuffle=False, num_workers=0)

    print(f"✅ Dataset ready → Train: {len(train_dataset)} | Val: {len(val_dataset)}")
    return train_loader, val_loader, scaler_geo