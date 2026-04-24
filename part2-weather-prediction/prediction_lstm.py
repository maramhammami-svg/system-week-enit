import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import sys
import io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# Style
# ============================================================
plt.rcParams.update({
    "figure.facecolor" : "#f9f9f9",
    "axes.facecolor"   : "#ffffff",
    "axes.grid"        : True,
    "grid.alpha"       : 0.4,
    "grid.linestyle"   : "--",
    "font.size"        : 10,
    "axes.titlesize"   : 13,
    "axes.titleweight" : "bold",
    "axes.labelsize"   : 11,
})

# ============================================================
# 1. Load & Clean Data
# ============================================================
df = pd.read_csv("donnees_capteur.csv", encoding="utf-8-sig")
df["datetime"] = pd.to_datetime(df["datetime"])
df = df.set_index("datetime").sort_index()

segments = []
for day, grp in df.groupby(df.index.date):
    rs = grp[['temperature', 'humidite']].resample('5min').mean()
    rs = rs.interpolate(method='time')
    segments.append(rs)

ts_clean = pd.concat(segments).dropna()
ts5_temp = ts_clean['temperature'].resample('5min').mean().dropna()
ts5_hum  = ts_clean['humidite'].resample('5min').mean().dropna()

# ============================================================
# 2. LSTM Setup
# ============================================================
LOOKBACK = 12
EPOCHS   = 100
HIDDEN   = 64
LR       = 0.001

def normalize(series):
    mn, mx = series.min(), series.max()
    return (series - mn) / (mx - mn), mn, mx

def denormalize(values, mn, mx):
    return values * (mx - mn) + mn

def make_sequences(data, lookback):
    X, y = [], []
    for i in range(len(data) - lookback):
        X.append(data[i:i+lookback])
        y.append(data[i+lookback])
    return np.array(X), np.array(y)

class LSTMModel(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        self.lstm   = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.linear(out[:, -1, :])

def train_lstm(series, lookback=LOOKBACK, epochs=EPOCHS):
    norm, mn, mx = normalize(series)
    data = norm.values.astype(np.float32)

    X, y = make_sequences(data, lookback)
    X_t  = torch.tensor(X).unsqueeze(-1)
    y_t  = torch.tensor(y).unsqueeze(-1)

    split = int(len(X_t) * 0.8)
    X_train, X_test = X_t[:split], X_t[split:]
    y_train, y_test = y_t[:split], y_t[split:]

    loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)

    model     = LSTMModel(hidden_size=HIDDEN)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    model.train()
    for epoch in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        if (epoch+1) % 20 == 0:
            print(f"  Epoch {epoch+1}/{epochs} — loss: {loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        pred_norm = model(X_test).squeeze().numpy()
        true_norm = y_test.squeeze().numpy()

    pred_vals = denormalize(pred_norm, mn, mx)
    true_vals = denormalize(true_norm, mn, mx)

    rmse = np.sqrt(np.mean((true_vals - pred_vals)**2))
    mae  = np.mean(np.abs(true_vals - pred_vals))

    return model, mn, mx, norm, rmse, mae

def forecast_lstm(model, series_norm, mn, mx, steps):
    model.eval()
    data    = series_norm.values.astype(np.float32)
    context = list(data[-LOOKBACK:])
    preds   = []

    with torch.no_grad():
        for _ in range(steps):
            x   = torch.tensor(context[-LOOKBACK:]).unsqueeze(0).unsqueeze(-1)
            out = model(x).item()
            preds.append(out)
            context.append(out)

    return denormalize(np.array(preds), mn, mx)

# ============================================================
# 3. Train LSTM
# ============================================================
print("🔁 Training LSTM for Temperature...")
model_temp, mn_t, mx_t, norm_temp, lstm_rmse_temp, lstm_mae_temp = train_lstm(ts5_temp)

print("\n🔁 Training LSTM for Humidity...")
model_hum, mn_h, mx_h, norm_hum, lstm_rmse_hum, lstm_mae_hum = train_lstm(ts5_hum)

lstm_score = 0.6 * lstm_rmse_temp + 0.4 * lstm_rmse_hum

print("\n--- LSTM Evaluation ---")
print(f"MAE  temp = {lstm_mae_temp:.3f}  |  hum = {lstm_mae_hum:.3f}")
print(f"RMSE temp = {lstm_rmse_temp:.3f}  |  hum = {lstm_rmse_hum:.3f}")
print(f"Challenge Score = {lstm_score:.3f}")

# ============================================================
# 4. Final Forecast: Thursday 12h-14h
# ============================================================
future_index = pd.date_range(start="2026-03-05 12:00", end="2026-03-05 13:55", freq="5min")

final_temp = ts5_temp[ts5_temp.index < "2026-03-05 12:00"]
final_hum  = ts5_hum[ts5_hum.index  < "2026-03-05 12:00"]

norm_final_temp = (final_temp - mn_t) / (mx_t - mn_t)
norm_final_hum  = (final_hum  - mn_h) / (mx_h - mn_h)

lstm_pred_temp = forecast_lstm(model_temp, norm_final_temp, mn_t, mx_t, len(future_index))
lstm_pred_hum  = forecast_lstm(model_hum,  norm_final_hum,  mn_h, mx_h, len(future_index))

# Export CSV
submission = pd.DataFrame({
    'datetime':    future_index.strftime('%Y-%m-%d %H:%M'),
    'temperature': lstm_pred_temp,
    'humidity':    lstm_pred_hum
})
submission.to_csv("prediction_lstm_jeudi.csv", index=False)
print("\n✅ Saved to 'prediction_lstm_jeudi.csv'")
print(submission)

# ============================================================
# 5. Visualization
# ============================================================
hist_x = list(range(len(final_temp)))
fore_x = list(range(len(final_temp), len(final_temp) + len(future_index)))
all_x  = hist_x + fore_x

N = max(1, len(all_x) // 20)
indices_affiches = list(range(0, len(all_x), N))
all_datetimes    = list(final_temp.index) + list(future_index)
etiquettes       = [all_datetimes[i].strftime("%d/%m\n%H:%M") for i in indices_affiches]

fig, axes = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Temperature
axes[0].plot(hist_x, final_temp.values, color="#e74c3c", linewidth=1.5, label="Historique")
axes[0].fill_between(hist_x, final_temp.values, final_temp.min() - 0.5, alpha=0.12, color="#e74c3c")
axes[0].plot(fore_x, lstm_pred_temp, color="#8e44ad", linewidth=2, linestyle="--", label="Prévision LSTM 12h-14h")
axes[0].fill_between(fore_x, lstm_pred_temp, final_temp.min() - 0.5, alpha=0.2, color="#8e44ad")
axes[0].axvline(x=len(final_temp)-1, color="gray", linestyle=":", linewidth=1.5, label="Début prévision")
axes[0].set_title("Prévision Température LSTM - Jeudi 05/03/2026 12h-14h")
axes[0].set_ylabel("Température (°C)")
axes[0].legend(loc="upper right")

# Humidity
axes[1].plot(hist_x, final_hum.values, color="#2980b9", linewidth=1.5, label="Historique")
axes[1].fill_between(hist_x, final_hum.values, final_hum.min() - 0.5, alpha=0.12, color="#2980b9")
axes[1].plot(fore_x, lstm_pred_hum, color="#8e44ad", linewidth=2, linestyle="--", label="Prévision LSTM 12h-14h")
axes[1].fill_between(fore_x, lstm_pred_hum, final_hum.min() - 0.5, alpha=0.2, color="#8e44ad")
axes[1].axvline(x=len(final_hum)-1, color="gray", linestyle=":", linewidth=1.5, label="Début prévision")
axes[1].set_title("Prévision Humidité LSTM - Jeudi 05/03/2026 12h-14h")
axes[1].set_ylabel("Humidité (%)")
axes[1].set_xlabel("Date / Heure")
axes[1].legend(loc="upper right")

axes[1].set_xticks(indices_affiches)
axes[1].set_xticklabels(etiquettes, ha="center")

plt.tight_layout()
plt.savefig("prediction_lstm_jeudi.png", dpi=150, bbox_inches="tight")
print("\n📊 prediction_lstm_jeudi.png sauvegardé")
plt.show()
plt.close()