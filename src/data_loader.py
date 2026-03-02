"""
data_loader.py
Load compact.csv and reconstruct SIR compartments from real COVID-19 data.
"""

import numpy as np
import pandas as pd

GAMMA = 1 / 18       # recovery rate (18-day infectious window)
WINDOW_I = 18        # rolling sum window for active infected estimate
MIN_DAYS = 200       # minimum non-zero-case days for country eligibility


def load_compact(csv_path: str = "compact.csv") -> pd.DataFrame:
    """
    Load compact.csv and filter out OWID aggregate rows and rows without continent.
    Returns a DataFrame sorted by (country, date).
    """
    df = pd.read_csv(csv_path, low_memory=False)
    df["date"] = pd.to_datetime(df["date"])

    # Remove OWID aggregates (World, continents, income groups)
    mask = df["continent"].notna() & ~df["code"].astype(str).str.startswith("OWID")
    df = df[mask].copy()

    # Ensure population is valid
    df = df[df["population"].notna() & (df["population"] > 0)]

    df = df.sort_values(["country", "date"]).reset_index(drop=True)
    return df


def reconstruct_sir(df_country: pd.DataFrame) -> pd.DataFrame:
    """
    Given a single-country DataFrame (already filtered and sorted by date),
    reconstruct SIR compartments and add normalized columns.

    Adds columns:
        I_comp, R_comp, S_comp           - absolute SIR compartment estimates
        S_norm, I_norm, R_norm           - normalized by population [0,1]
        reproduction_rate_filled         - ffilled reproduction_rate (fallback 1.0)
        stringency_norm                  - stringency_index / 100, ffilled
        vaxx_norm                        - people_fully_vaccinated_per_hundred / 100, ffilled
        ncsmpm_raw                       - new_cases_smoothed_per_million, ffilled

    Population conservation is approximate (I = rolling window, not exact).
    """
    df = df_country.copy()
    N = float(df["population"].iloc[0])

    # --- Fill missing case data ---
    df["new_cases"] = df["new_cases"].ffill().fillna(0.0).clip(lower=0)
    df["total_cases"] = df["total_cases"].ffill().fillna(0.0).clip(lower=0)

    # --- Reconstruct active infected as 18-day rolling sum of new cases ---
    I = df["new_cases"].rolling(window=WINDOW_I, min_periods=1).sum().clip(lower=0)
    df["I_comp"] = I

    # Recovered+dead = cumulative cases minus active infected
    df["R_comp"] = (df["total_cases"] - I).clip(lower=0)
    df["S_comp"] = (N - df["total_cases"]).clip(lower=0)

    # --- Normalize by population ---
    df["S_norm"] = df["S_comp"] / N
    df["I_norm"] = df["I_comp"] / N
    df["R_norm"] = df["R_comp"] / N

    # --- Fill exogenous features ---
    df["reproduction_rate_filled"] = (
        df["reproduction_rate"].ffill().fillna(1.0)
    )
    df["stringency_norm"] = (
        df["stringency_index"].ffill().fillna(0.0) / 100.0
    )
    df["vaxx_norm"] = (
        df["people_fully_vaccinated_per_hundred"].ffill().fillna(0.0) / 100.0
    )
    df["ncsmpm_raw"] = (
        df["new_cases_smoothed_per_million"].ffill().fillna(0.0).clip(lower=0)
    )

    return df


def get_eligible_countries(df: pd.DataFrame, min_days: int = MIN_DAYS) -> list:
    """
    Return sorted list of country names that have at least min_days rows
    with total_cases > 0.
    """
    counts = (
        df[df["total_cases"] > 0]
        .groupby("country")
        .size()
    )
    return sorted(counts[counts >= min_days].index.tolist())


def build_country_registry(eligible_countries: list) -> dict:
    """
    Return an ordered dict mapping country_name -> integer ID (0-based, alphabetical).
    """
    return {country: idx for idx, country in enumerate(sorted(eligible_countries))}


def load_country(df: pd.DataFrame, country: str) -> pd.DataFrame:
    """
    Convenience wrapper: filter df to a single country and run reconstruct_sir.
    """
    df_c = df[df["country"] == country].copy()
    if df_c.empty:
        raise ValueError(f"Country '{country}' not found in DataFrame.")
    return reconstruct_sir(df_c)


if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "compact.csv"

    print(f"Loading {csv_path} ...")
    df = load_compact(csv_path)
    print(f"Loaded {len(df):,} rows, {df['country'].nunique()} countries")

    eligible = get_eligible_countries(df)
    print(f"Eligible countries (>={MIN_DAYS} days with cases): {len(eligible)}")

    # Spot-check US
    us = load_country(df, "United States")
    conservation = (us["S_norm"] + us["I_norm"] + us["R_norm"]).max()
    print(f"US rows: {len(us)} | max(S+I+R): {conservation:.4f} (expect <= 1.001)")
    print(us[["date", "S_norm", "I_norm", "R_norm", "reproduction_rate_filled"]].tail(3).to_string())
