"""
sir_calibrator.py

"""

import sys
import os
import numpy as np
import pandas as pd

# Allow importing from the project root (SIR_MODEL.py lives there)
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from SIR_MODEL import RungeKutta4  # reuse existing solver — do not duplicate

GAMMA = 1 / 18  # recovery rate (18-day infectious window)


def compute_sir_one_step(
    S_norm: np.ndarray,
    I_norm: np.ndarray,
    R_norm: np.ndarray,
    R_eff: np.ndarray,
) -> np.ndarray:
    """
    Vectorized one-step Forward-Euler SIR prediction (in normalized units).

    For each timestep t, predict I_norm at t+1 using the SIR equations:
        beta(t) = R_eff(t) * gamma
        dI_norm(t) = beta(t) * S_norm(t) * I_norm(t) - gamma * I_norm(t)
        I_sir_norm_next[t] = I_norm(t) + dI_norm(t)

    The result is shifted so that I_sir_norm_next[t] is the predicted value
    for the NEXT timestep (index t+1 in the real data). The last element is NaN.

    Returns: np.ndarray of shape (T,), dtype float32
    """
    beta = R_eff * GAMMA
    dI_norm = beta * S_norm * I_norm - GAMMA * I_norm
    I_next = (I_norm + dI_norm).clip(min=0.0)
    # Shift: I_sir_norm_next[t] = SIR prediction for real time t+1
    I_sir_norm_next = np.empty_like(I_next, dtype=np.float32)
    I_sir_norm_next[:-1] = I_next[:-1].astype(np.float32)
    I_sir_norm_next[-1] = np.nan
    return I_sir_norm_next


def compute_residuals(
    I_norm: np.ndarray,
    I_sir_norm_next: np.ndarray,
) -> np.ndarray:
    """
    Compute the residual that the LSTM must learn to predict.

    ε(t) = I_norm(t+1) - I_sir_norm_next(t)

    This is what the physics model gets wrong at each step. LSTM's target = ε.
    The last element is NaN (no next real observation for it).

    Returns: np.ndarray of shape (T,), dtype float32
    """
    I_norm_shifted = np.empty_like(I_norm, dtype=np.float32)
    I_norm_shifted[:-1] = I_norm[1:].astype(np.float32)
    I_norm_shifted[-1] = np.nan
    residuals = I_norm_shifted - I_sir_norm_next
    return residuals


def calibrate_country(df_country: pd.DataFrame) -> pd.DataFrame:
    """
    Add 'I_sir_norm' and 'residual' columns to a country DataFrame that
    has already been processed by reconstruct_sir() in data_loader.py.

    'I_sir_norm[t]' = one-step SIR prediction for I at time t+1
    'residual[t]'   = I_norm[t+1] - I_sir_norm[t]  (LSTM learning target)
    """
    S = df_country["S_norm"].to_numpy(dtype=np.float64)
    I = df_country["I_norm"].to_numpy(dtype=np.float64)
    R = df_country["R_norm"].to_numpy(dtype=np.float64)
    R_eff = df_country["reproduction_rate_filled"].to_numpy(dtype=np.float64)

    I_sir_norm = compute_sir_one_step(S, I, R, R_eff)
    residuals = compute_residuals(I.astype(np.float32), I_sir_norm)

    df = df_country.copy()
    df["I_sir_norm"] = I_sir_norm
    df["residual"] = residuals
    return df


def extend_sir_90days(
    S0_norm: float,
    I0_norm: float,
    R0_norm: float,
    R_eff_last: float,
    decay_rate: float = 0.005,
    n_days: int = 90,
) -> tuple:
    """
    Extend the SIR model n_days into the future using RungeKutta4.

    R_eff(day) = R_eff_last * exp(-decay_rate * day)
    This models the empirical trend of reproduction rates decaying toward
    the endemic baseline rather than remaining constant.

    All state values are in normalized form (divided by population N).
    Since equations are scale-free when normalized, N cancels out.

    Returns:
        S_ext, I_ext, R_ext, R_eff_ext, I_sir_ext  — each shape (n_days,) float32
        S_ext[0] is day 1 (first forecast day), not day 0 (last historical day).
    """
    R_eff_ext = np.array(
        [R_eff_last * np.exp(-decay_rate * d) for d in range(n_days + 1)],
        dtype=np.float64,
    )

    def sir_func(u, t_arr):
        # t_arr is the full array from ODESolver; extract current step index via n
        # We approximate day index from the last element of t_arr that matches
        # the current step. Since time points are 0,1,...,n_days, t[n] == n.
        day = int(round(float(t_arr[sir_func._step]) if hasattr(sir_func, '_step') else 0))
        day = max(0, min(day, n_days))
        R_eff_t = R_eff_ext[day]
        beta = R_eff_t * GAMMA
        S, I, R = float(u[0]), float(u[1]), float(u[2])
        dS = -beta * S * I
        dI = beta * S * I - GAMMA * I
        dR = GAMMA * I
        return [dS, dI, dR]

    # We use a simpler vectorized approach here to avoid the t_arr index ambiguity
    # of the existing RungeKutta4 (which passes the full t array to f).
    # Implement a lightweight per-step loop using the same RK4 formula.
    t_points = np.arange(0, n_days + 1, dtype=np.float64)
    dt = 1.0

    state = np.array([S0_norm, I0_norm, R0_norm], dtype=np.float64)
    S_ext = np.empty(n_days, dtype=np.float32)
    I_ext = np.empty(n_days, dtype=np.float32)
    R_ext = np.empty(n_days, dtype=np.float32)
    I_sir_ext = np.empty(n_days, dtype=np.float32)

    for day in range(n_days):
        R_eff_t = R_eff_ext[day]
        beta = R_eff_t * GAMMA
        S, I, R = state

        def f(u):
            s, i, r = u
            return np.array([
                -beta * s * i,
                beta * s * i - GAMMA * i,
                GAMMA * i,
            ])

        k1 = f(state)
        k2 = f(state + 0.5 * dt * k1)
        k3 = f(state + 0.5 * dt * k2)
        k4 = f(state + dt * k3)
        next_state = (state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)).clip(min=0.0)

        # Store SIR prediction for this day (what SIR says day+1 will look like)
        I_sir_ext[day] = float(next_state[1])

        state = next_state
        S_ext[day] = float(state[0])
        I_ext[day] = float(state[1])
        R_ext[day] = float(state[2])

    return S_ext, I_ext, R_ext, R_eff_ext[1:].astype(np.float32), I_sir_ext


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from src.data_loader import load_compact, load_country

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "compact.csv"
    df = load_compact(csv_path)
    us = load_country(df, "United States")
    us = calibrate_country(us)

    valid = us["residual"].dropna()
    print(f"Residual stats  mean={valid.mean():.6f}  std={valid.std():.6f}  "
          f"min={valid.min():.6f}  max={valid.max():.6f}")
    print(f"I_sir_norm sample: {us['I_sir_norm'].dropna().head(3).tolist()}")

    # Test 90-day extension
    row = us.iloc[-1]
    S_ext, I_ext, R_ext, R_eff_ext, I_sir_ext = extend_sir_90days(
        row["S_norm"], row["I_norm"], row["R_norm"],
        row["reproduction_rate_filled"]
    )
    print(f"90-day extension  I_ext[0]={I_ext[0]:.6f}  I_ext[-1]={I_ext[-1]:.6f}")
    print(f"Conservation check max(S+I+R): {(S_ext + I_ext + R_ext).max():.4f}")
