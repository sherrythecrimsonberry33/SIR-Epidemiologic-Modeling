"""
lstm_model.py


architecture:
  - Country embedding (Embedding) () per-country learned offset)


  - Bidirectional LSTM encoder — captures full 30-day context


  - Temporal self-attention  (weights which days matter most)

  - Unidirectional LSTM decoder — (produces one-step forecast)
  - MC Dropout (calibrated uncertainty at inference via stochastic forward passes)


  - Linear head — outputs scalar residual ε
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class TemporalAttention(nn.Module):
    """
    Single-head scaled dot-product self-attention over the sequence dimension.

    Input:  x of shape [batch, seq_len, d_model]
    Output: context of shape [batch, seq_len, d_model] (residual + LayerNorm)
            attn_weights of shape [batch, seq_len, seq_len]

    Rationale: Different days in the 30-day window contribute differently to
    the residual. Self-attention learns to weight them without manual feature
    engineering (e.g., wave peak 15 days ago vs. noise from yesterday).
    """

    def __init__(self, d_model: int, d_key: int = 64):
        super().__init__()
        self.W_Q = nn.Linear(d_model, d_key, bias=False)
        self.W_K = nn.Linear(d_model, d_key, bias=False)
        self.W_V = nn.Linear(d_model, d_model, bias=False)
        self.scale = d_key ** -0.5
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor):
        Q = self.W_Q(x)                                      # [B, T, d_key]
        K = self.W_K(x)                                      # [B, T, d_key]
        V = self.W_V(x)                                      # [B, T, d_model]
        scores = torch.bmm(Q, K.transpose(1, 2)) * self.scale  # [B, T, T]
        weights = F.softmax(scores, dim=-1)                  # [B, T, T]
        context = torch.bmm(weights, V)                      # [B, T, d_model]
        out = self.norm(context + x)                         # residual + LN
        return out, weights


class SIRResidualLSTM(nn.Module):
    """
    Predicts the residual ε(t) = I_real(t+1) - I_sir(t+1).
    Final forecast: I_forecast(t+1) = I_sir(t+1) + ε(t)

    Input features (8 per timestep):
        [S_norm, I_norm, R_norm, R_eff,
         new_cases_smoothed_per_million_norm,
         stringency_norm, vaxx_norm, I_sir_norm]

    Country embedding is concatenated at each timestep, giving LSTM input
    of shape [batch, seq_len, n_features + embed_dim].

    Novel design choices:
    1. Bidirectional encoder: historical window is fully observed, so bidir
       captures both rising-wave and cresting-wave patterns simultaneously.
    2. Temporal attention: learns to focus on the most informative days.
    3. MC Dropout: 50 stochastic inference passes → posterior ± 2σ CI.
    4. Country embedding: one model for 230 countries with learned per-country
       offsets; enables knowledge transfer from data-rich to sparse countries.
    """

    def __init__(
        self,
        n_features: int = 8,
        n_countries: int = 230,
        embed_dim: int = 16,
        hidden_size: int = 128,
        num_encoder_layers: int = 2,
        dropout: float = 0.2,
        seq_len: int = 30,
    ):
        super().__init__()
        self.seq_len = seq_len

        # --- Country embedding ---
        self.country_emb = nn.Embedding(n_countries, embed_dim)

        # --- Bidirectional LSTM encoder ---
        lstm_input_size = n_features + embed_dim  # 24
        self.encoder = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=hidden_size,
            num_layers=num_encoder_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_encoder_layers > 1 else 0.0,
        )
        d_model = hidden_size * 2  # 256 (bidir output)

        # --- Temporal self-attention ---
        self.attention = TemporalAttention(d_model=d_model, d_key=64)

        # --- Project bidir context to unidirectional decoder init state ---
        self.h0_proj = nn.Linear(d_model, hidden_size)
        self.c0_proj = nn.Linear(d_model, hidden_size)

        # --- Unidirectional LSTM decoder (single step) ---
        self.decoder = nn.LSTM(
            input_size=d_model,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        # --- MC Dropout + output head ---
        self.mc_dropout = nn.Dropout(p=dropout)
        self.head = nn.Linear(hidden_size, 1)

    def forward(
        self,
        x: torch.Tensor,         # [batch, seq_len, n_features]
        country_id: torch.Tensor,  # [batch]
    ) -> torch.Tensor:
        """Returns scalar residual prediction of shape [batch, 1]."""
        B, T, _ = x.shape

        # Expand country embedding across sequence dimension
        emb = self.country_emb(country_id)           # [B, embed_dim]
        emb_exp = emb.unsqueeze(1).expand(-1, T, -1) # [B, T, embed_dim]
        lstm_in = torch.cat([x, emb_exp], dim=-1)    # [B, T, n_features+embed_dim]

        # Bidirectional encoder
        enc_out, _ = self.encoder(lstm_in)            # [B, T, 256]

        # Temporal self-attention
        attn_out, _ = self.attention(enc_out)         # [B, T, 256]

        # Use last attended position as context for decoder init
        ctx = attn_out[:, -1, :]                      # [B, 256]
        h0 = self.h0_proj(ctx).unsqueeze(0)           # [1, B, 128]
        c0 = self.c0_proj(ctx).unsqueeze(0)           # [1, B, 128]

        # One-step decoder
        dec_in = ctx.unsqueeze(1)                     # [B, 1, 256]
        dec_out, _ = self.decoder(dec_in, (h0, c0))  # [B, 1, 128]

        out = self.mc_dropout(dec_out[:, -1, :])      # [B, 128]
        return self.head(out)                          # [B, 1]

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        country_id: torch.Tensor,
        n_passes: int = 50,
    ):
        """
        MC Dropout inference: force train() mode to keep dropout stochastic.
        Run n_passes forward passes and return (mean, std) each of shape [batch, 1].

        This gives calibrated confidence intervals without an ensemble model.
        """
        was_training = self.training
        self.train()  # activates dropout stochasticity
        with torch.no_grad():
            preds = torch.stack(
                [self(x, country_id) for _ in range(n_passes)], dim=0
            )  # [n_passes, B, 1]
        if not was_training:
            self.eval()
        return preds.mean(dim=0), preds.std(dim=0)


if __name__ == "__main__":
    import sys
    torch.manual_seed(42)

    model = SIRResidualLSTM(n_countries=230)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    x = torch.randn(4, 30, 8)
    cid = torch.tensor([0, 1, 2, 3])

    model.eval()
    out = model(x, cid)
    print(f"Forward pass output shape: {out.shape}")  # expect [4, 1]

    mean, std = model.predict_with_uncertainty(x, cid, n_passes=10)
    print(f"MC mean shape: {mean.shape}  std shape: {std.shape}")
    print(f"MC std (non-zero confirms dropout is active): {std.mean().item():.6f}")
