# COVID-19 Epidemiological Modeling: SIR + Physics-Informed LSTM Residual Learning

> A two-phase project — a classical compartmental SIR model solved with a custom Runge-Kutta 4 ODE framework that was completed as a university project. It has evolved into a  physics-informed residual learning pipeline combining SIR mathematics with a Bidirectional LSTM, Temporal Self-Attention, and Monte Carlo Dropout .

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [SIR Model Overview](#2-sir-model-overview)
3. [Mathematical Framework](#3-mathematical-framework)
4. [Numerical Methods](#4-numerical-methods)
5. [Phase 1 — Classical SIR Model](#5-phase-1--classical-sir-model)
6. [Phase 2 — Production SIR + LSTM Residual Pipeline](#6-phase-2--production-sir--lstm-residual-pipeline)
   - [6.1 Motivation & Design Philosophy](#61-motivation--design-philosophy)
   - [6.2 Data Pipeline](#62-data-pipeline)
   - [6.3 SIR Calibration & Residual Formulation](#63-sir-calibration--residual-formulation)
   - [6.4 LSTM Architecture](#64-lstm-architecture)
   - [6.5 Training Procedure](#65-training-procedure)
   - [6.6 Monte Carlo Dropout Uncertainty](#66-monte-carlo-dropout-uncertainty)
   - [6.7 Autoregressive Forecasting](#67-autoregressive-forecasting)
7. [Web Dashboard](#7-web-dashboard)
8. [References](#8-references)

---

## 1. Project Overview

This project implements COVID-19 spread modeling across two distinct phases:

**Phase 1 (`SIR_MODEL.py`, `SIR_MODEL_ML.py`)** implements the classical SIR compartmental model with a custom object-oriented ODE solver hierarchy. The system is solved numerically using a 4th-order Runge-Kutta (RK4) integrator across a 250-day simulation window for 50 countries across 6 continents.

**Phase 2 (`src/`)** addresses a fundamental scientific limitation of the original ML component — training a GradientBoostingRegressor on RK4 simulation output is mathematically invalid, as the solver is deterministic and produces no learnable signal. The redesigned system instead trains a **PyTorch Bidirectional LSTM** to learn the structured residual between the SIR mathematical prediction and real-world observed case trajectories, using 6 years of daily empirical data across 50 countries.

---

## 2. SIR Model Overview

The SIR model partitions the population $N$ into three mutually exclusive compartments:

| Compartment | Symbol | Description |
|---|---|---|
| Susceptible | $S(t)$ | Individuals not yet infected and capable of contracting the disease |
| Infected | $I(t)$ | Currently infectious individuals capable of transmitting |
| Recovered/Removed | $R(t)$ | Individuals who have recovered (and gained immunity) or died |

**Model assumptions:**
- Constant population: $N = S(t) + I(t) + R(t)$ for all $t$
- Homogeneous mixing — every susceptible individual has equal contact probability
- No births, deaths (non-disease), or immigration during the simulation window
- Recovery confers permanent immunity (closed epidemic)

The SIR framework was introduced by Kermack & McKendrick [1] and remains the canonical foundation for compartmental epidemic modeling.

---

## 3. Mathematical Framework

### 3.1 SIR Differential Equations

The system of ODEs governing compartment evolution:

$$\frac{dS}{dt} = -\frac{\beta S I}{N}$$

$$\frac{dI}{dt} = \frac{\beta S I}{N} - \gamma I$$

$$\frac{dR}{dt} = \gamma I$$

**Parameters:**

| Symbol | Name | Value / Source |
|---|---|---|
| $\beta$ | Transmission rate | $\beta = R_0 \cdot \gamma$ |
| $\gamma$ | Recovery rate | $1/18 \approx 0.0556$ day$^{-1}$ (18-day infectious period) |
| $R_0$ | Basic reproduction number | Phase 1: $\frac{R_1 + R_2}{2}$ from regional estimates; Phase 2: $R_{\text{eff}}(t)$ from empirical data |

### 3.2 Basic Reproduction Number

$R_0$ governs epidemic trajectory: the disease spreads when $R_0 > 1$ and decays when $R_0 < 1$.

**Phase 1:** $R_0$ is estimated as the mean of two empirically-derived regional values:

$$R_0 = \frac{R_1 + R_2}{2}$$

**Phase 2:** The time-varying effective reproduction number $R_{\text{eff}}(t)$ is read directly from the `reproduction_rate` column of the Our World in Data dataset [11], updated daily per country. This gives a far more accurate picture of how transmission rates evolve through interventions, variants, and vaccination.

---

## 4. Numerical Methods

### 4.1 Fourth-Order Runge-Kutta (RK4)

The ODE system is solved numerically using the classical RK4 method [2], which achieves 4th-order accuracy in the step size $h$. The custom implementation defines a base `ODESolver` class with `ForwardEuler` and `RungeKutta4` as concrete subclasses.

$$k_1 = h f(t_n,\ y_n)$$
$$k_2 = h f\!\left(t_n + \tfrac{h}{2},\ y_n + \tfrac{k_1}{2}\right)$$
$$k_3 = h f\!\left(t_n + \tfrac{h}{2},\ y_n + \tfrac{k_2}{2}\right)$$
$$k_4 = h f(t_n + h,\ y_n + k_3)$$
$$y_{n+1} = y_n + \frac{1}{6}(k_1 + 2k_2 + 2k_3 + k_4)$$

where $h$ is the step size, $f$ is the SIR system, and $y_n = [S_n, I_n, R_n]^T$.

**Usage in this project:**
- **Phase 1:** RK4 solves the full 250-day SIR trajectory for a user-selected country.
- **Phase 2 (training):** One-step Forward Euler is used to generate per-timestep $I_{\text{SIR}}(t+1)$ predictions efficiently across all training days for all 50 countries.
- **Phase 2 (forecasting):** RK4 is used to extend the SIR model 90 days beyond the last observed data point, with a time-varying $\beta(t) = R_{\text{eff}}(t) \cdot \gamma$ and exponential decay $R_{\text{eff}}(t) = R_{\text{eff,last}} \cdot e^{-\lambda t}$ ($\lambda = 0.005$) to model the empirical transition toward endemic equilibrium.

---

## 5. Phase 1 — Classical SIR Model

**Files:** `SIR_MODEL.py`, `SIR_MODEL_ML.py`

**Data:** Three hand-curated CSVs covering 50 countries across 6 continents (January 2021 snapshot).

| File | Contents |
|---|---|
| `CONTINENTS.csv` | Continent, Country, numeric country code |
| `INFECTED.csv` | Active cases, total removed (recovered + deceased) |
| `RVAL.csv` | Two empirical $R_0$ estimates per country, population |

**Pipeline:**
1. User selects a continent and country via interactive CLI prompt
2. Initial conditions $[S_0, I_0, R_0]$ are loaded from the CSVs; $S_0 = N - I_0 - R_0$
3. $R_0 = (R_1 + R_2) / 2$; $\beta = R_0 \cdot \gamma$
4. `RungeKutta4` solves the SIR ODE over 250 daily time steps
5. User selects a compartment to plot (S, I, or R), then the combined SIR plot is shown

**Classical SIR model function (implemented in `SIR_MODEL.py`):**
```python
def SIR_model(u, t):
    gamma = 1 / 18
    beta  = R0 * gamma
    S, I, R = u[0], u[1], u[2]
    dS = -beta * S * I / N
    dI =  beta * S * I / N - gamma * I
    dR =  gamma * I
    return [dS, dI, dR]
```

---

## 6. Phase 2 — Production SIR + LSTM Residual Pipeline

**Files:** `src/data_loader.py`, `src/sir_calibrator.py`, `src/lstm_model.py`, `src/train.py`, `src/predict.py`, `src/export_json.py`

### 6.1 Motivation & Design Philosophy

The original ML component (`SIR_MODEL_ML.py`) trained a `GradientBoostingRegressor` on trajectories produced by the same RK4 solver it was trying to "predict." Because RK4 is a deterministic integrator, the model was simply fitting a smooth function to its own output — the ML added no epidemiological signal whatsoever.

The redesigned system adopts a **physics-informed residual learning** approach [5, 10]:

$$I_{\text{forecast}}(t+1) = \underbrace{I_{\text{SIR}}(t+1)}_{\text{physics}} + \underbrace{\varepsilon(t)}_{\text{LSTM}}$$

The SIR model handles the structural dynamics of epidemic spread; the LSTM learns only the **residual** $\varepsilon(t)$ — the structured deviation caused by factors the compartmental model cannot capture: policy interventions, behavioral change, variant emergence, vaccination rollout, and reporting artifacts. This reduces the magnitude of the learning target by approximately 100× compared to predicting raw trajectories.

### 6.2 Data Pipeline

**Source:** Our World in Data COVID-19 dataset (`compact.csv`) [11] — a single flat file containing daily observations from 2020-01-01 to 2026-02-08 for 236 countries, of which **229 have at least 200 days of non-zero case counts** (the eligibility threshold). Training in this project uses the **50-country curated regional subset** from `CONTINENTS.csv`.

**Key columns used:**

| Column | Role |
|---|---|
| `new_cases` | Reconstructing active infected $I(t)$ |
| `total_cases` | Reconstructing $R(t)$ and $S(t)$ |
| `reproduction_rate` | Time-varying $R_{\text{eff}}(t)$ for $\beta(t)$ |
| `stringency_index` | Government intervention proxy (LSTM feature) |
| `people_fully_vaccinated_per_hundred` | Vaccination coverage (LSTM feature) |
| `new_cases_smoothed_per_million` | Smoothed incidence rate (LSTM feature) |
| `population` | Normalization denominator |

**SIR compartment reconstruction from real data** (`src/data_loader.py`):

$$I(t) = \sum_{\tau=t-17}^{t} \Delta C(\tau) \quad \text{(18-day rolling sum of new cases)}$$

$$R(t) = C(t) - I(t) \quad \text{(cumulative cases minus active infected)}$$

$$S(t) = N - C(t)$$

where $C(t)$ denotes cumulative confirmed cases. All compartments are normalized by population $N$ to give $\hat{S}, \hat{I}, \hat{R} \in [0, 1]$.

Missing `reproduction_rate` values (common before March 2020 and after January 2023) are forward-filled and defaulted to 1.0. Missing `stringency_index` and vaccination figures are forward-filled and defaulted to 0.

### 6.3 SIR Calibration & Residual Formulation

For each timestep $t$, a one-step Forward Euler SIR prediction is computed (`src/sir_calibrator.py`):

$$\hat{I}_{\text{SIR}}(t+1) = \hat{I}(t) + \Delta t \left[\frac{\beta(t) \hat{S}(t) \hat{I}(t)}{1} - \gamma \hat{I}(t)\right]$$

where $\beta(t) = R_{\text{eff}}(t) \cdot \gamma$ and the normalized equations already have $N$ factored out. The LSTM's training target is:

$$\varepsilon(t) = \hat{I}_{\text{real}}(t+1) - \hat{I}_{\text{SIR}}(t+1)$$

Across all 50 training countries, the residual distribution has mean $\approx 2.2 \times 10^{-5}$ and standard deviation $\approx 2.45 \times 10^{-4}$, compared to raw $\hat{I}$ values with a range of $\approx 0.04$ — confirming the ~100× variance reduction from learning residuals rather than full trajectories.

### 6.4 LSTM Architecture

The model (`src/lstm_model.py`) is a `SIRResidualLSTM` with the following forward pass:

```
Input x: [batch, 30, 8]
  features per timestep:
    [Ŝ, Î, R̂, R_eff, new_cases_smoothed_per_million_norm,
     stringency_index / 100, vaxx_per_hundred / 100, Î_SIR]

Country Embedding: Embedding(n_countries, 16)
  → expanded to [batch, 30, 16], concatenated → [batch, 30, 24]

Bidirectional LSTM Encoder [3, 4]:
  hidden_size=128, num_layers=2, dropout=0.2
  → [batch, 30, 256]

Temporal Self-Attention [6]:
  W_Q, W_K: Linear(256 → 64)  |  W_V: Linear(256 → 256)
  scores = (Q · Kᵀ) / √64
  context = softmax(scores) · V  →  LayerNorm(context + x)
  → [batch, 30, 256]

Context vector: attn_out[:, −1, :]  → [batch, 256]

Decoder init:
  h₀ = Linear(256 → 128).unsqueeze(0)
  c₀ = Linear(256 → 128).unsqueeze(0)

Unidirectional LSTM Decoder (1 step):
  input: context.unsqueeze(1)  → [batch, 1, 128]

MC Dropout (p=0.2)
Linear head: 128 → 1  →  scalar residual ε
```

**Total parameters:** ~919,000

**Design rationale:**

| Component | Justification |
|---|---|
| Bidirectional encoder | The 30-day historical window is fully observed at inference — bidirectionality captures both the rising and falling phases of epidemic waves simultaneously, producing richer context vectors than a unidirectional encoder |
| Temporal self-attention [6] | Different days in the lookback window contribute unequally to the next-day residual — a wave peak 10 days ago is more informative than a noise spike from yesterday. Self-attention learns these weights end-to-end without manual feature engineering |
| Country embedding | A single shared model with 16-dimensional learned per-country offset vectors; enables knowledge transfer from data-rich countries (USA, UK, Germany) to data-sparse ones, rather than requiring 50 separate models |
| Residual target | The LSTM learns only the physics gap, not epidemic dynamics from scratch. This narrows the function space and dramatically accelerates convergence |

### 6.5 Training Procedure

**Dataset construction** (`src/train.py`): For each eligible country, a rolling 30-day window dataset is built. Each sample $i$ contains:
- `x`: $[30, 8]$ feature tensor (the 8-feature window)
- `country_id`: integer index into the country embedding table
- `y`: scalar residual $\varepsilon$ at position $i + 30$

A chronological **70% train / 15% validation / 15% test** split is applied *per country* before concatenation, preventing any data leakage across time.

**Optimization:**

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam [7] — lr=$10^{-3}$, weight\_decay=$10^{-4}$ |
| LR Schedule | CosineAnnealingWarmRestarts [8] — $T_0=10$, $T_\text{mult}=2$ |
| Loss | MSE + $0.01 \times L_1$ regularization |
| Gradient clipping | max\_norm = 1.0 |
| Early stopping | patience = 15 epochs (monitor val loss) |
| Batch size | 256 |
| Checkpoint | Best validation loss → `models/best_lstm.pt` |

The checkpoint stores `model_state`, `country_registry`, `epoch`, `val_loss`, `n_countries`, `seq_len`, and `n_features` for fully reproducible loading.

### 6.6 Monte Carlo Dropout Uncertainty

At inference, the model remains in `train()` mode so dropout masks are sampled stochastically [9]. $N_{\text{passes}} = 50$ independent forward passes are executed per prediction step, yielding a posterior predictive distribution over the residual:

$$\{\varepsilon^{(1)}, \varepsilon^{(2)}, \ldots, \varepsilon^{(50)}\} \xrightarrow{} \mu_\varepsilon,\ \sigma_\varepsilon$$

The final 90-day confidence interval is:

$$I_{\text{upper}}(t) = \text{clip}\!\left(I_{\text{SIR}}(t) + \mu_\varepsilon + 2\sigma_\varepsilon,\ 0,\ 1\right)$$
$$I_{\text{lower}}(t) = \text{clip}\!\left(I_{\text{SIR}}(t) + \mu_\varepsilon - 2\sigma_\varepsilon,\ 0,\ 1\right)$$

This provides calibrated $\pm 2\sigma$ uncertainty bands without an expensive ensemble or any changes to model architecture — the same dropout network used during training doubles as a Bayesian approximation at inference [9].

### 6.7 Autoregressive Forecasting

The 90-day forecast (`src/predict.py`) proceeds autoregressively:

1. Initialize a 30-day sliding window from the last 30 observed days.
2. For each forecast day $d = 1, \ldots, 90$:
   - Compute $R_{\text{eff}}(d) = R_{\text{eff,last}} \cdot e^{-0.005 \cdot d}$ (endemic decay)
   - Compute one-step SIR prediction $\hat{I}_{\text{SIR}}(d)$ via Forward Euler
   - Run 50 MC Dropout passes → $\mu_\varepsilon$, $\sigma_\varepsilon$
   - $\hat{I}_{\text{forecast}}(d) = \text{clip}(\hat{I}_{\text{SIR}}(d) + \mu_\varepsilon,\ 0,\ 1)$
   - Slide the window: append $[\hat{S}(d),\ \hat{I}_{\text{forecast}}(d),\ \hat{R}(d),\ R_{\text{eff}}(d),\ \ldots]$
3. Output: historical arrays + 90-day forecast arrays + $\pm 2\sigma$ CI, serialized as per-country JSON.

---

## 7. Web Dashboard

Pre-computed predictions are exported as static JSON files and served via a React 18 + Vite + Tailwind CSS + Recharts frontend, deployable to Netlify as a fully static site.

**Features:**
- Country selector with continent grouping and search filter (50 countries)
- Interactive `ComposedChart`: historical SIR curves (solid), SIR-only extension (grey dashed), LSTM forecast (accent dashed), $\pm 2\sigma$ confidence band (filled area)
- Metrics panel: latest $R_{\text{eff}}$, historical peak infected (% of population + date), data currency
- Timeline range slider to zoom any sub-window of the 2020–2026 span
- Toggle visibility of Susceptible, Infected, and Recovered curves independently

**Deployment:**
```bash
# After training and exporting JSONs
cd web && npm install && npm run build
# → deploy web/dist/ to Netlify (netlify.toml pre-configured)
```

---

## 8. References

### Epidemiological Modeling

[1] Kermack, W. O., & McKendrick, A. G. (1927). A contribution to the mathematical theory of epidemics. *Proceedings of the Royal Society of London, Series A*, 115(772), 700–721. https://doi.org/10.1098/rspa.1927.0118

[2] Side, S., et al. (2018). Numerical solution of SIR model for transmission of tuberculosis by Runge-Kutta method. *Journal of Physics: Conference Series*, 1040, 012021. https://doi.org/10.1088/1742-6596/1040/1/012021

[3] Bakar, S. S., & Razali, N. (2020). Solving SEIR Model Using Symmetrized Runge Kutta Methods. *International Islamic University Malaysia*.

### Deep Learning — Sequence Models

[4] Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation*, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

[5] Schuster, M., & Paliwal, K. K. (1997). Bidirectional recurrent neural networks. *IEEE Transactions on Signal Processing*, 45(11), 2673–2681. https://doi.org/10.1109/78.650093

[6] Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention is all you need. *Advances in Neural Information Processing Systems (NeurIPS)*, 30. https://arxiv.org/abs/1706.03762

### Optimization

[7] Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *3rd International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980

[8] Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic gradient descent with warm restarts. *5th International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1608.03983

### Uncertainty Quantification

[9] Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian approximation: Representing model uncertainty in deep learning. *Proceedings of the 33rd International Conference on Machine Learning (ICML)*, 48, 1050–1059. https://proceedings.mlr.press/v48/gal16.html

### Physics-Informed & Hybrid Epidemic Modeling

[10] Han, S., Stelz, L., Stoecker, H., Wang, L., & Zhou, K. (2024). Approaching epidemiological dynamics of COVID-19 with physics-informed neural networks. *Journal of the Franklin Institute*, 361(6), 106671. https://doi.org/10.1016/j.jfranklin.2024.106671

### Data Sources

[11] Mathieu, E., Ritchie, H., Rodés-Guirao, L., Appel, C., Giattino, C., Hasell, J., Macdonald, B., Dattani, S., Beltekian, D., Ortiz-Ospina, E., & Roser, M. (2020). Coronavirus pandemic (COVID-19). *Our World in Data*. Retrieved from https://ourworldindata.org/coronavirus — GitHub: https://github.com/owid/covid-19-data

[12] World Health Organization. (2021). WHO Coronavirus (COVID-19) Dashboard. https://data.who.int/dashboards/covid19/cases

[13] Centre for Evidence-Based Medicine. (2020). When will it be over? An introduction to viral reproduction numbers, $R_0$ and $R_e$. https://www.cebm.net/covid-19/when-will-it-be-over-an-introduction-to-viral-reproduction-numbers-r0-and-re/
