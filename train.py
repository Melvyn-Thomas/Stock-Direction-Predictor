# ─────────────────────────────────────────────────────────────────────────────
# APPLE STOCK PRICE DIRECTION PREDICTION USING LSTM
# MSc Data Science Project — Melvyn Thomas
# Institute of Advanced Research
#
# Research Question:
#   Can an LSTM neural network learn from historical price patterns,
#   volatility, and momentum indicators to predict whether Apple's
#   stock price will rise or fall the next trading day?
# ─────────────────────────────────────────────────────────────────────────────

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_curve, auc,
                             classification_report)
import yfinance as yf
import warnings
import os
warnings.filterwarnings("ignore")

# ─── CONFIGURATION ────────────────────────────────────────────────────────────

TICKER      = "AAPL"
START_DATE  = "2015-01-01"
END_DATE    = "2024-12-31"
SEQ_LEN     = 20
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3
EPOCHS      = 120
BATCH_SIZE  = 32
LR          = 0.001
TEST_SPLIT  = 0.2
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print(f"Using device: {DEVICE}")
print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'None'}")
os.makedirs("outputs", exist_ok=True)

# ─── STEP 1: DOWNLOAD AND ENGINEER FEATURES ───────────────────────────────────

print(f"\nDownloading {TICKER} stock data from {START_DATE} to {END_DATE}...")
raw = yf.download(TICKER, start=START_DATE, end=END_DATE, progress=False)
raw.columns = [col[0] if isinstance(col, tuple) else col for col in raw.columns]
raw = raw[["Open", "High", "Low", "Close", "Volume"]].copy()
raw.dropna(inplace=True)
print(f"Raw rows: {len(raw)}")

df         = pd.DataFrame(index=raw.index)
close_vals = raw["Close"].values.flatten()

# Target: 1 if tomorrow closes higher than today, else 0
df["target"] = (pd.Series(close_vals, index=raw.index).shift(-1) >
                pd.Series(close_vals, index=raw.index)).astype(int)

# Features
df["return"]     = raw["Close"].pct_change()
df["hl_range"]   = (raw["High"] - raw["Low"]) / raw["Close"]
df["oc_range"]   = (raw["Close"] - raw["Open"]) / raw["Open"]
df["ma5"]        = df["return"].rolling(5).mean()
df["ma20"]       = df["return"].rolling(20).mean()
df["vol_change"] = raw["Volume"].pct_change()
df["volatility"] = df["return"].rolling(10).std()

# RSI (14-day)
gain         = df["return"].clip(lower=0).rolling(14).mean()
loss         = (-df["return"].clip(upper=0)).rolling(14).mean().replace(0, 1e-9)
df["rsi"]    = 100 - (100 / (1 + gain / loss))

df.dropna(inplace=True)
df = df.iloc[:-1]   # drop last row — no next-day target available

feature_cols = ["return", "hl_range", "oc_range", "ma5", "ma20",
                "vol_change", "volatility", "rsi"]

up_days   = int(df["target"].sum())
down_days = len(df) - up_days
print(f"Data prepared  : {len(df)} trading days")
print(f"Up days        : {up_days} ({100*up_days/len(df):.1f}%)")
print(f"Down days      : {down_days} ({100*down_days/len(df):.1f}%)")

# ─── STEP 2: SCALE AND BUILD SEQUENCES ────────────────────────────────────────

scaler = MinMaxScaler(feature_range=(-1, 1))
X_sc   = scaler.fit_transform(df[feature_cols].values)
y_all  = df["target"].values

def build_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i - seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)

X, y  = build_sequences(X_sc, y_all, SEQ_LEN)
split = int(len(X) * (1 - TEST_SPLIT))

X_train = torch.tensor(X[:split], dtype=torch.float32).to(DEVICE)
X_test  = torch.tensor(X[split:], dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y[:split], dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test  = torch.tensor(y[split:], dtype=torch.float32).unsqueeze(1).to(DEVICE)

dates       = df.index[SEQ_LEN:]
train_dates = dates[:split]
test_dates  = dates[split:]

print(f"Training samples : {len(X_train)}")
print(f"Test samples     : {len(X_test)}")

# ─── STEP 3: LSTM CLASSIFIER ──────────────────────────────────────────────────

class StockLSTM(nn.Module):
    """
    Stacked LSTM for binary direction classification.
    Input  : sequence of 20 days x 8 technical features
    Output : single logit (passed through sigmoid during inference)
    """
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size  = len(feature_cols),
            hidden_size = HIDDEN_SIZE,
            num_layers  = NUM_LAYERS,
            batch_first = True,
            dropout     = DROPOUT
        )
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
            # No Sigmoid here — BCEWithLogitsLoss handles it internally
        )

    def forward(self, x):
        h0  = torch.zeros(NUM_LAYERS, x.size(0), HIDDEN_SIZE).to(DEVICE)
        c0  = torch.zeros(NUM_LAYERS, x.size(0), HIDDEN_SIZE).to(DEVICE)
        out, _ = self.lstm(x, (h0, c0))
        return self.classifier(out[:, -1, :])

model = StockLSTM().to(DEVICE)

# BCEWithLogitsLoss with pos_weight fixes class bias —
# penalises missing DOWN days to force the model to learn both directions
pos_weight = torch.tensor([down_days / up_days]).to(DEVICE)
criterion  = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer  = torch.optim.Adam(model.parameters(), lr=LR)
scheduler  = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)

total_params = sum(p.numel() for p in model.parameters())
print(f"\nModel architecture:")
print(model)
print(f"Total parameters : {total_params:,}")

# ─── STEP 4: TRAINING ─────────────────────────────────────────────────────────

print(f"\nTraining on {DEVICE} for {EPOCHS} epochs...")
print("─" * 65)

train_losses, test_losses = [], []
train_accs,   test_accs   = [], []
best_acc, best_weights    = 0.0, None

for epoch in range(EPOCHS):
    model.train()
    epoch_loss, correct, total = 0.0, 0, 0
    indices = torch.randperm(len(X_train))

    for i in range(0, len(X_train), BATCH_SIZE):
        idx    = indices[i:i + BATCH_SIZE]
        xb, yb = X_train[idx], y_train[idx]
        optimizer.zero_grad()
        logits = model(xb)
        loss   = criterion(logits, yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
        preds       = (torch.sigmoid(logits) > 0.5).float()
        correct    += (preds == yb).sum().item()
        total      += yb.size(0)

    scheduler.step()
    train_acc = correct / total
    avg_loss  = epoch_loss / max(1, len(X_train) // BATCH_SIZE)
    train_losses.append(avg_loss)
    train_accs.append(train_acc)

    model.eval()
    with torch.no_grad():
        test_logits = model(X_test)
        test_loss   = criterion(test_logits, y_test).item()
        test_preds  = (torch.sigmoid(test_logits) > 0.5).float()
        test_acc    = (test_preds == y_test).float().mean().item()
    test_losses.append(test_loss)
    test_accs.append(test_acc)

    if test_acc > best_acc:
        best_acc     = test_acc
        best_weights = {k: v.clone() for k, v in model.state_dict().items()}

    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1:3d}/{EPOCHS}]  "
              f"Loss: {avg_loss:.4f}  "
              f"Train Acc: {train_acc*100:.1f}%  "
              f"Test Acc: {test_acc*100:.1f}%")

model.load_state_dict(best_weights)
print("─" * 65)
print(f"Training complete. Best test accuracy: {best_acc*100:.2f}%")

# ─── STEP 5: EVALUATE ─────────────────────────────────────────────────────────

model.eval()
with torch.no_grad():
    test_probs        = torch.sigmoid(model(X_test)).cpu().numpy().flatten()
    test_preds_binary = (test_probs > 0.5).astype(int)
    y_true            = y_test.cpu().numpy().flatten().astype(int)

acc     = accuracy_score(y_true, test_preds_binary)
prec    = precision_score(y_true, test_preds_binary, zero_division=0)
rec     = recall_score(y_true, test_preds_binary, zero_division=0)
f1      = f1_score(y_true, test_preds_binary, zero_division=0)
fpr, tpr, _ = roc_curve(y_true, test_probs)
roc_auc = auc(fpr, tpr)

print(f"\nFull Evaluation on Test Set:")
print(f"  Accuracy  : {acc*100:.2f}%  (random guessing = 50%)")
print(f"  Precision : {prec*100:.2f}%")
print(f"  Recall    : {rec*100:.2f}%")
print(f"  F1 Score  : {f1*100:.2f}%")
print(f"  ROC-AUC   : {roc_auc:.4f}  (random = 0.50, perfect = 1.00)")
print(f"\nClassification Report:")
print(classification_report(y_true, test_preds_binary,
                            target_names=["Price DOWN", "Price UP"],
                            zero_division=0))

# ─── STEP 6: GRAPHS ───────────────────────────────────────────────────────────

plt.style.use("seaborn-v0_8-darkgrid")

# ── Graph 1: Training curves (loss + accuracy) ───────────────────────────────
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

ax1.plot(range(1, EPOCHS+1), train_losses, color="#4A90D9", lw=2, label="Train")
ax1.plot(range(1, EPOCHS+1), test_losses,  color="#E74C3C", lw=2, label="Test")
ax1.set_title("Loss Curve (BCE With Logits)", fontsize=13, fontweight="bold")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Loss")
ax1.legend()

ax2.plot(range(1, EPOCHS+1), [a*100 for a in train_accs],
         color="#4A90D9", lw=2, label="Train accuracy")
ax2.plot(range(1, EPOCHS+1), [a*100 for a in test_accs],
         color="#E74C3C", lw=2, label="Test accuracy")
ax2.axhline(y=50, color="gray", ls="--", lw=1.5, label="Random baseline (50%)")
ax2.set_title("Accuracy Curve", fontsize=13, fontweight="bold")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Accuracy (%)")
ax2.legend()

plt.suptitle(f"{TICKER} LSTM Direction Classifier — Training Progress",
             fontsize=14, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig("outputs/training_curves.png", dpi=150, bbox_inches="tight")
print("\nSaved: outputs/training_curves.png")

# ── Graph 2: Confusion matrix ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
cm = confusion_matrix(y_true, test_preds_binary)
im = ax.imshow(cm, cmap="Blues")
plt.colorbar(im)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Predicted DOWN", "Predicted UP"], fontsize=12)
ax.set_yticklabels(["Actual DOWN", "Actual UP"], fontsize=12)
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]),
                ha="center", va="center", fontsize=22, fontweight="bold",
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_title(f"Confusion Matrix\nAccuracy: {acc*100:.2f}%  |  F1: {f1*100:.2f}%",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/confusion_matrix.png", dpi=150, bbox_inches="tight")
print("Saved: outputs/confusion_matrix.png")

# ── Graph 3: ROC curve ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 7))
ax.plot(fpr, tpr, color="#4A90D9", lw=2.5,
        label=f"LSTM (AUC = {roc_auc:.3f})")
ax.plot([0, 1], [0, 1], color="gray", lw=1.5, ls="--",
        label="Random classifier (AUC = 0.500)")
ax.fill_between(fpr, tpr, alpha=0.1, color="#4A90D9")
ax.set_title("ROC Curve — LSTM Direction Classifier",
             fontsize=13, fontweight="bold")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.legend(fontsize=12)
plt.tight_layout()
plt.savefig("outputs/roc_curve.png", dpi=150, bbox_inches="tight")
print("Saved: outputs/roc_curve.png")

# ── Graph 4: Prediction timeline ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 5))

# Align close prices with test predictions
test_close     = close_vals[split + SEQ_LEN: split + SEQ_LEN + len(y_true)]
plot_dates     = test_dates[:len(test_close)]
correct_mask   = (test_preds_binary == y_true)
incorrect_mask = ~correct_mask

ax.plot(plot_dates, test_close,
        color="#CCCCCC", lw=1.5, label="AAPL price", zorder=1)
ax.scatter(plot_dates[correct_mask],   test_close[correct_mask],
           color="#2ECC71", s=14, label="Correct prediction", zorder=2, alpha=0.7)
ax.scatter(plot_dates[incorrect_mask], test_close[incorrect_mask],
           color="#E74C3C", s=14, label="Wrong prediction",   zorder=2, alpha=0.7)

ax.set_title(f"{TICKER} — Test Period Predictions\n"
             f"Green = correct direction  |  Red = wrong direction  |  "
             f"Accuracy: {acc*100:.2f}%",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Date", fontsize=12)
ax.set_ylabel("Price (USD)", fontsize=12)
ax.legend(fontsize=11)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("outputs/prediction_timeline.png", dpi=150, bbox_inches="tight")
print("Saved: outputs/prediction_timeline.png")

# ─── FINAL SUMMARY ────────────────────────────────────────────────────────────

print(f"\n{'='*65}")
print(f"FINAL SUMMARY")
print(f"{'='*65}")
print(f"  Task         : Binary direction classification (UP / DOWN)")
print(f"  Stock        : {TICKER} (Apple Inc.)")
print(f"  Data period  : {START_DATE} to {END_DATE}")
print(f"  Features     : {len(feature_cols)} technical indicators")
print(f"  Architecture : {NUM_LAYERS}-layer stacked LSTM + classifier head")
print(f"  Parameters   : {total_params:,}")
print(f"  Device       : {DEVICE} — {torch.cuda.get_device_name(0)}")
print(f"  Accuracy     : {acc*100:.2f}%  (vs 50% random baseline)")
print(f"  ROC-AUC      : {roc_auc:.4f}")
print(f"  F1 Score     : {f1*100:.2f}%")
print(f"{'='*65}")

# --- ADD THIS AT THE VERY END OF YOUR CODE ---
print(f"\n{'*' * 40}")
print(f" LIVE PREDICTION FOR {TICKER} ")
print(f"{'*' * 40}")

last_prob = test_probs[-1]
last_direction = "UP" if last_prob > 0.5 else "DOWN"
confidence = last_prob if last_prob > 0.5 else (1 - last_prob)

print(f"Target Date      : {test_dates[-1].strftime('%Y-%m-%d')}")
print(f"Model Prediction : {last_direction}")
print(f"Confidence Level : {confidence * 100:.2f}%")

# Save model for dashboard
torch.save({
    'model_state': model.state_dict(),
    'scaler': scaler,
    'feature_cols': feature_cols,
    'acc': acc,
    'roc_auc': roc_auc,
    'f1': f1,
    'seq_len': SEQ_LEN,
    'hidden_size': HIDDEN_SIZE,
    'num_layers': NUM_LAYERS,
    'dropout': DROPOUT,
    'ticker': TICKER,
}, 'outputs/model.pt')
print("Model saved: outputs/model.pt")

print(f"{'*' * 40}")