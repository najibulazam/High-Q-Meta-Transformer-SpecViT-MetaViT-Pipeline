# train_metavit.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from utils.data_loader import get_meta_loaders
from models.metavit import MetaViT

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

def train_metavit():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, _ = get_meta_loaders()

    os.makedirs("saved_models", exist_ok=True)

    metavit_config = config.get('metavit', {})
    legacy_model   = config.get('model', {})

    num_params  = legacy_model.get('num_parameters', 5)
    spec_points = config.get('simulation', {}).get('wavelength_points', 1000)
    embed_dim   = metavit_config.get('embed_dim',        legacy_model.get('embed_dim', 128))
    num_heads   = metavit_config.get('num_heads',        legacy_model.get('num_heads', 8))
    depth       = metavit_config.get('depth',            legacy_model.get('depth', 6))
    dim_ff      = metavit_config.get('dim_feedforward',  embed_dim * 2)
    lr          = metavit_config.get('learning_rate',    legacy_model.get('learning_rate', 0.001))
    epochs      = metavit_config.get('epochs',           legacy_model.get('epochs', 1000))

    param_names = ["H", "Px", "Py", "R1", "R2"]

    model = MetaViT(
        spectrum_points=spec_points,
        num_parameters=num_params,
        embed_dim=embed_dim,
        num_heads=num_heads,
        depth=depth,
        dim_feedforward=dim_ff
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=7, factor=0.5)
    best_val_loss = float('inf')

    print("Starting MetaViT Training Pipeline...")
    for epoch in range(epochs):

        # ---- Training ----
        model.train()
        train_loss = 0.0
        for geometries, spectra in train_loader:
            geometries, spectra = geometries.to(device), spectra.to(device)
            optimizer.zero_grad()
            outputs = model(spectra)
            loss = criterion(outputs, geometries)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * spectra.size(0)

        # ---- Validation ----
        model.eval()
        val_loss = 0.0
        per_param_loss = torch.zeros(num_params).to(device)

        with torch.no_grad():
            for geometries, spectra in val_loader:
                geometries, spectra = geometries.to(device), spectra.to(device)
                outputs = model(spectra)
                loss = criterion(outputs, geometries)
                val_loss      += loss.item() * spectra.size(0)
                per_param_loss += ((outputs - geometries) ** 2).mean(dim=0)

        train_loss     /= len(train_loader.dataset)
        val_loss       /= len(val_loader.dataset)
        per_param_loss /= len(val_loader)
        scheduler.step(val_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")
            param_str = "  ".join(
                [f"{name}:{per_param_loss[i]:.4f}" for i, name in enumerate(param_names)]
            )
            print(f"  Per-param MSE → {param_str}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "saved_models/best_metavit.pth")

    print(f"MetaViT Training Completed. Best Validation Loss: {best_val_loss:.6f}")

if __name__ == "__main__":
    train_metavit()