"""
train.py


sample sage:
    py -3 src/train.py
    py -3 src/train.py --epochs 2 --debug_countries "United States,Germany,Brazil"
    py -3 src/train.py --epochs 100 --batch_size 512 --lr 0.001
"""

import argparse
import os
import sys

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data_loader import (
    GAMMA,
    build_country_registry,
    get_eligible_countries,
    load_compact,
    load_country,
)
from src.lstm_model import SIRResidualLSTM
from src.sir_calibrator import calibrate_country

SEQ_LEN = 30       # 30-day rolling window
N_FEATURES = 8     # features per timestep


class EpidemicDataset(Dataset):
    """
    Rolling-window dataset for a single country.

    Each sample i provides:
        x:          torch.float32 [SEQ_LEN, N_FEATURES]
                    window of [S_norm, I_norm, R_norm, R_eff,
                               ncsmpm_norm, stringency_norm, vaxx_norm, I_sir_norm]
        country_id: int
        y:          torch.float32  (scalar residual at t = window_end)

    Temporal split is applied before construction; pass only the desired slice
    of the country DataFrame.
    """

    def __init__(
        self,
        df_country: "pd.DataFrame",
        country_id: int,
        ncsmpm_max: float,
    ):
        import pandas as pd

        df = df_country.copy()

        # Normalize new_cases_smoothed_per_million by per-country max
        ncsmpm_max = max(ncsmpm_max, 1.0)
        df["ncsmpm_norm"] = (df["ncsmpm_raw"] / ncsmpm_max).clip(0, 1)

        # Drop rows where residual is NaN (last row, and initial zero-case rows)
        df = df.dropna(subset=["residual", "I_sir_norm"])

        # Build feature matrix
        feat_cols = [
            "S_norm", "I_norm", "R_norm",
            "reproduction_rate_filled",
            "ncsmpm_norm",
            "stringency_norm",
            "vaxx_norm",
            "I_sir_norm",
        ]
        self.features = df[feat_cols].to_numpy(dtype=np.float32)
        self.targets = df["residual"].to_numpy(dtype=np.float32)
        self.country_id = country_id
        self.n = len(self.features) - SEQ_LEN

    def __len__(self):
        return max(0, self.n)

    def __getitem__(self, i):
        x = self.features[i : i + SEQ_LEN]           # [SEQ_LEN, N_FEATURES]
        y = self.targets[i + SEQ_LEN]                  # scalar (residual at t+SEQ_LEN)
        return (
            torch.from_numpy(x),
            torch.tensor(self.country_id, dtype=torch.long),
            torch.tensor(y, dtype=torch.float32),
        )


def build_datasets(
    df_all,
    country_registry: dict,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> tuple:
    """
    Build train / val / test datasets across all eligible countries.
    Temporal split is done PER COUNTRY (chronological, no shuffle).

    Returns: (train_ds, val_ds, test_ds)
    """
    train_parts, val_parts, test_parts = [], [], []

    for country, cid in country_registry.items():
        try:
            df_c = load_country(df_all, country)
            df_c = calibrate_country(df_c)
        except Exception:
            continue

        ncsmpm_max = float(df_c["ncsmpm_raw"].max())
        n = len(df_c)
        i_train = int(n * train_frac)
        i_val = int(n * (train_frac + val_frac))

        for parts_list, slice_ in [
            (train_parts, df_c.iloc[:i_train]),
            (val_parts,   df_c.iloc[i_train:i_val]),
            (test_parts,  df_c.iloc[i_val:]),
        ]:
            ds = EpidemicDataset(slice_, cid, ncsmpm_max)
            if len(ds) > 0:
                parts_list.append(ds)

    def _concat(parts):
        return ConcatDataset(parts) if parts else ConcatDataset([])

    return _concat(train_parts), _concat(val_parts), _concat(test_parts)


def train(
    csv_path: str = "compact.csv",
    checkpoint_dir: str = "models",
    epochs: int = 100,
    batch_size: int = 256,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 15,
    grad_clip: float = 1.0,
    l1_lambda: float = 0.01,
    debug_countries: str = None,
    countries_csv: str = None,
    device: str = None,
) -> None:

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    os.makedirs(checkpoint_dir, exist_ok=True)

    print("Loading data ...")
    df_all = load_compact(csv_path)
    eligible = get_eligible_countries(df_all)

    if countries_csv:
        import pandas as pd
        allowed = set(pd.read_csv(countries_csv)["Country"].str.strip().tolist())
        eligible = [c for c in eligible if c in allowed]
        print(f"Filtered to {len(eligible)} countries from {countries_csv}")

    if debug_countries:
        eligible = [c.strip() for c in debug_countries.split(",") if c.strip() in eligible]
        print(f"Debug mode: training on {eligible}")

    country_registry = build_country_registry(eligible)
    n_countries = len(country_registry)
    print(f"Countries: {n_countries}")

    print("Building datasets ...")
    train_ds, val_ds, test_ds = build_datasets(df_all, country_registry)
    print(f"Train: {len(train_ds):,}  Val: {len(val_ds):,}  Test: {len(test_ds):,}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device == "cuda"))
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=0, pin_memory=(device == "cuda"))

    model = SIRResidualLSTM(n_countries=n_countries).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2
    )
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        # --- Train ---
        model.train()
        train_losses = []
        for x, cid, y in train_loader:
            x, cid, y = x.to(device), cid.to(device), y.to(device)
            pred = model(x, cid).squeeze(1)               # [B]
            mse = criterion(pred, y)
            l1 = sum(p.abs().mean() for p in model.parameters())
            loss = mse + l1_lambda * l1
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            train_losses.append(mse.item())
        scheduler.step(epoch)

        train_loss = float(np.mean(train_losses))

        # --- Validate ---
        model.eval()
        val_losses = []
        with torch.no_grad():
            for x, cid, y in val_loader:
                x, cid, y = x.to(device), cid.to(device), y.to(device)
                pred = model(x, cid).squeeze(1)
                val_losses.append(criterion(pred, y).item())
        val_loss = float(np.mean(val_losses)) if val_losses else float("inf")

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train_loss={train_loss:.6e}  val_loss={val_loss:.6e}  "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        # --- Checkpoint + early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            ckpt_path = os.path.join(checkpoint_dir, "best_lstm.pt")
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "country_registry": country_registry,
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "n_countries": n_countries,
                    "seq_len": SEQ_LEN,
                    "n_features": N_FEATURES,
                },
                ckpt_path,
            )
            print(f"  ** Checkpoint saved (val_loss={val_loss:.6e}) **")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch} (patience={patience}).")
                break

    print(f"\nTraining complete. Best val_loss={best_val_loss:.6e}")
    print(f"Checkpoint: {os.path.join(checkpoint_dir, 'best_lstm.pt')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SIRResidualLSTM")
    parser.add_argument("--csv_path", default="compact.csv")
    parser.add_argument("--checkpoint_dir", default="models")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--l1_lambda", type=float, default=0.01)
    parser.add_argument("--debug_countries", type=str, default=None,
                        help='Comma-separated country names for quick smoke test')
    parser.add_argument("--countries_csv", type=str, default=None,
                        help='CSV with a Country column to restrict training set (e.g. CONTINENTS.csv)')
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    train(**vars(args))
