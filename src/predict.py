"""
predict.py

"""

import os
import sys
from collections import deque
from datetime import timedelta

import numpy as np
import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.data_loader import GAMMA, load_compact, load_country
from src.lstm_model import SIRResidualLSTM
from src.sir_calibrator import calibrate_country, extend_sir_90days

SEQ_LEN = 30       # must match training
N_FEATURES = 8


def load_model(
    checkpoint_path: str = "models/best_lstm.pt",
    device: str = "cpu",
) -> tuple:
    """
    Load a saved checkpoint.
    Returns (model, country_registry) where model is in train() mode for MC dropout.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    country_registry = ckpt["country_registry"]
    n_countries = ckpt.get("n_countries", len(country_registry))

    model = SIRResidualLSTM(n_countries=n_countries)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.train()  # keep dropout active for MC inference
    return model, country_registry


def _normalize_ncsmpm(df_country) -> float:
    """Return per-country max of new_cases_smoothed_per_million (min 1)."""
    return max(float(df_country["ncsmpm_raw"].max()), 1.0)


def _make_feature_row(
    S_norm: float,
    I_norm: float,
    R_norm: float,
    R_eff: float,
    ncsmpm: float,
    ncsmpm_max: float,
    stringency_norm: float,
    vaxx_norm: float,
    I_sir_norm: float,
) -> list:
    return [
        S_norm,
        I_norm,
        R_norm,
        R_eff,
        float(np.clip(ncsmpm / ncsmpm_max, 0, 1)),
        stringency_norm,
        vaxx_norm,
        I_sir_norm,
    ]


def predict_country(
    country: str,
    df_all,
    model: SIRResidualLSTM,
    country_registry: dict,
    n_mc_passes: int = 50,
    forecast_days: int = 90,
    device: str = "cpu",
) -> dict:
    """
    Generate historical SIR values + LSTM-corrected 90-day forecast.

    Returns a dict suitable for JSON serialization:
        dates       : list[str]           historical + forecast dates
        S           : list[float|None]    historical S_norm  (None for forecast)
        I           : list[float|None]    historical I_norm  (None for forecast)
        R           : list[float|None]    historical R_norm  (None for forecast)
        I_sir       : list[float]         SIR-only prediction (all days)
        I_forecast  : list[float|None]    LSTM-corrected forecast (None for historical)
        I_upper     : list[float|None]    mean + 2*std CI (None for historical)
        I_lower     : list[float|None]    (mean - 2*std).clip(0) CI
        metrics     : dict
    """
    if country not in country_registry:
        raise ValueError(f"Country '{country}' not in model's country registry.")

    cid = country_registry[country]

    # --- Historical data ---
    df_c = load_country(df_all, country)
    df_c = calibrate_country(df_c)

    ncsmpm_max = _normalize_ncsmpm(df_c)

    feat_cols = [
        "S_norm", "I_norm", "R_norm",
        "reproduction_rate_filled",
        "ncsmpm_raw",
        "stringency_norm",
        "vaxx_norm",
        "I_sir_norm",
    ]

    # Drop NaN rows (first 17 rows for rolling window, last row for residual)
    df_valid = df_c.dropna(subset=["I_sir_norm"]).copy()
    df_valid["ncsmpm_norm"] = (df_valid["ncsmpm_raw"] / ncsmpm_max).clip(0, 1)

    hist_dates = df_valid["date"].dt.strftime("%Y-%m-%d").tolist()
    hist_S = df_valid["S_norm"].tolist()
    hist_I = df_valid["I_norm"].tolist()
    hist_R = df_valid["R_norm"].tolist()
    hist_I_sir = df_valid["I_sir_norm"].tolist()

    # --- 90-day SIR extension ---
    last_row = df_valid.iloc[-1]
    S_ext, I_ext, R_ext, R_eff_ext, I_sir_ext = extend_sir_90days(
        float(last_row["S_norm"]),
        float(last_row["I_norm"]),
        float(last_row["R_norm"]),
        float(last_row["reproduction_rate_filled"]),
        n_days=forecast_days,
    )

    # Build forecast dates
    last_date = df_valid["date"].iloc[-1]
    forecast_dates = [
        (last_date + timedelta(days=d + 1)).strftime("%Y-%m-%d")
        for d in range(forecast_days)
    ]

    # --- Initialize 30-day sliding window for LSTM ---
    feat_matrix = df_valid[
        ["S_norm", "I_norm", "R_norm",
         "reproduction_rate_filled",
         "ncsmpm_norm",
         "stringency_norm",
         "vaxx_norm",
         "I_sir_norm"]
    ].to_numpy(dtype=np.float32)

    window = deque(feat_matrix[-SEQ_LEN:].tolist(), maxlen=SEQ_LEN)

    cid_tensor = torch.tensor([cid], dtype=torch.long, device=device)

    vaxx_last = float(df_valid["vaxx_norm"].iloc[-1])
    si_last = float(df_valid["stringency_norm"].iloc[-1])

    forecast_means = []
    forecast_stds = []

    S_cur = float(last_row["S_norm"])
    I_cur = float(last_row["I_norm"])
    R_cur = float(last_row["R_norm"])

    for day in range(forecast_days):
        I_sir_next = float(I_sir_ext[day])
        R_eff_t = float(R_eff_ext[day])

        # LSTM MC inference on current window
        x_tensor = torch.tensor(
            list(window), dtype=torch.float32, device=device
        ).unsqueeze(0)  # [1, 30, 8]

        mean_res, std_res = model.predict_with_uncertainty(
            x_tensor, cid_tensor, n_passes=n_mc_passes
        )
        mean_res = float(mean_res.item())
        std_res = float(std_res.item())

        I_forecast = float(np.clip(I_sir_next + mean_res, 0, 1))
        forecast_means.append(I_forecast)
        forecast_stds.append(std_res)

        # Update SIR state using forecast I (not SIR I)
        S_next = float(S_ext[day])
        R_next = float(R_ext[day])

        # Estimate ncsmpm from forecast I
        N = float(df_c["population"].iloc[0])
        ncsmpm_est = float(np.clip(I_forecast * N / max(N / 1e6, 1), 0, ncsmpm_max))

        window.append(_make_feature_row(
            S_next, I_forecast, R_next,
            R_eff_t, ncsmpm_est, ncsmpm_max,
            si_last, vaxx_last, I_sir_next,
        ))

        S_cur, I_cur, R_cur = S_next, I_forecast, R_next

    # --- Compute CI ---
    I_upper = [
        float(np.clip(m + 2 * s, 0, 1))
        for m, s in zip(forecast_means, forecast_stds)
    ]
    I_lower = [
        float(np.clip(m - 2 * s, 0, 1))
        for m, s in zip(forecast_means, forecast_stds)
    ]

    # --- Historical peak ---
    peak_I = float(max(hist_I))
    peak_idx = hist_I.index(peak_I)
    peak_date = hist_dates[peak_idx]

    # --- Combine ---
    n_hist = len(hist_dates)
    all_dates = hist_dates + forecast_dates

    I_sir_all = hist_I_sir + I_sir_ext.tolist()
    S_all = hist_S + [None] * forecast_days
    I_all = hist_I + [None] * forecast_days
    R_all = hist_R + [None] * forecast_days
    I_forecast_all = [None] * n_hist + forecast_means
    I_upper_all = [None] * n_hist + I_upper
    I_lower_all = [None] * n_hist + I_lower

    return {
        "country": country,
        "dates": all_dates,
        "S": S_all,
        "I": I_all,
        "R": R_all,
        "I_sir": [float(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else 0.0
                  for v in I_sir_all],
        "I_forecast": I_forecast_all,
        "I_upper": I_upper_all,
        "I_lower": I_lower_all,
        "metrics": {
            "peak_I": round(peak_I, 6),
            "peak_date": peak_date,
            "R0_latest": round(float(last_row["reproduction_rate_filled"]), 4),
            "last_updated": hist_dates[-1],
        },
    }


if __name__ == "__main__":
    import json

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "compact.csv"
    ckpt_path = sys.argv[2] if len(sys.argv) > 2 else "models/best_lstm.pt"
    country = sys.argv[3] if len(sys.argv) > 3 else "United States"

    print(f"Loading model from {ckpt_path} ...")
    model, registry = load_model(ckpt_path)
    print(f"Countries in registry: {len(registry)}")

    print(f"Loading data from {csv_path} ...")
    df_all = load_compact(csv_path)

    print(f"Predicting: {country}")
    result = predict_country(country, df_all, model, registry, n_mc_passes=20)

    print(f"Total dates: {len(result['dates'])}")
    print(f"Metrics: {result['metrics']}")
    assert result["I_lower"][-1] <= result["I_forecast"][-1] <= result["I_upper"][-1], \
        "CI violation"
    print("CI assertion passed.")
    print(json.dumps(result["metrics"], indent=2))
