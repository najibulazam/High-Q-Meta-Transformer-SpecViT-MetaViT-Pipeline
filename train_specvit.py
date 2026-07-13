# train_specvit.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import yaml
import joblib
from utils.data_loader import get_meta_loaders
from models.specvit import SpecViT

with open("config.yaml", "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

def train_specvit():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader, scaler_geo = get_meta_loaders()
    
    os.makedirs("saved_models", exist_ok=True)
    joblib.dump(scaler_geo, "saved_models/scaler_geo.pkl")

    # Load SpecViT specific configuration with fallback to legacy 'model' config
    specvit_config = config.get('specvit', {})
    legacy_model = config.get('model', {})
    
    num_params = legacy_model.get('num_parameters', 5)
    spec_points = config.get('simulation', {}).get('wavelength_points', 1000)
    embed_dim = specvit_config.get('embed_dim', legacy_model.get('embed_dim', 64))
    num_heads = specvit_config.get('num_heads', legacy_model.get('num_heads', 8))
    depth = specvit_config.get('depth', legacy_model.get('depth', 6))
    dim_ff = specvit_config.get('dim_feedforward', embed_dim * 2)
    lr = specvit_config.get('learning_rate', legacy_model.get('learning_rate', 0.001))
    epochs = specvit_config.get('epochs', legacy_model.get('epochs', 1000))

    model = SpecViT(
        num_parameters=num_params,
        spectrum_points=spec_points,
        embed_dim=embed_dim,
        num_heads=num_heads,
        depth=depth,
        dim_feedforward=dim_ff
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(
        model.parameters(), 
        lr=lr, 
        weight_decay=1e-4
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=7, factor=0.5)
    best_val_loss = float('inf')

    print("Starting SpecViT Training Pipeline...")
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        for geometries, spectra in train_loader:
            geometries, spectra = geometries.to(device), spectra.to(device)

            optimizer.zero_grad()
            outputs = model(geometries)
            loss = criterion(outputs, spectra)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * geometries.size(0)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for geometries, spectra in val_loader:
                geometries, spectra = geometries.to(device), spectra.to(device)
                outputs = model(geometries)
                loss = criterion(outputs, spectra)
                val_loss += loss.item() * geometries.size(0)

        train_loss /= len(train_loader.dataset)
        val_loss /= len(val_loader.dataset)
        scheduler.step(val_loss)

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Train MSE: {train_loss:.6f} | Val MSE: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "saved_models/best_specvit.pth")

    print(f"SpecViT Training Completed. Best Validation Loss: {best_val_loss:.6f}")

if __name__ == "__main__":
    train_specvit()