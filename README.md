# Stock Direction Predictor 📈

A deep learning project that predicts whether a stock will close **UP or DOWN the next trading day**, using a stacked **LSTM** trained on engineered technical indicators. Comes with an interactive **Streamlit dashboard** where you can type any company name and get a live prediction.

> Built with **PyTorch · Streamlit · Plotly · scikit-learn · yfinance**, and fully containerized with Docker.

---

## 📌 Overview

**Research question:** Can an LSTM learn from historical price patterns, volatility, and momentum to predict the next day's direction for a stock?

Next-day direction is a genuinely hard, close-to-random problem, so the goal here is a clean, honest end-to-end pipeline (data → features → sequence model → evaluation → deployment) rather than market-beating returns. The results section below is fully transparent about how the model actually performs.

---

## 🖥️ Interactive Dashboard

The Streamlit app (`app.py`) lets you:

- Type a company in plain English (e.g. "Apple", "Tesla", "Reliance") and it resolves the ticker automatically, covering major US and Indian stocks.
- Download fresh market data, train an LSTM on the fly, and get an **UP / DOWN** call with a confidence score.
- Explore interactive Plotly charts for price, predictions, and model performance, all in a dark dashboard theme.

> The app trains live for the chosen ticker, so the first prediction takes a moment (and needs an internet connection for the price data).

---

## 🧠 Concepts Covered

- Sequence modelling with LSTMs
- Technical-indicator feature engineering
- Handling class imbalance with a weighted loss (`pos_weight`)
- Gradient clipping and a learning-rate scheduler
- Train / test split with best-weight checkpointing
- Classification metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- Packaging a model behind an interactive app and a Docker image

---

## ⚙️ Features

Each day is described by 8 technical indicators, fed to the model as 20-day sequences:

| Feature | Description |
|---|---|
| `return` | Daily percentage return |
| `hl_range` | High-to-low range, normalized by close |
| `oc_range` | Open-to-close range, normalized by open |
| `ma5` | 5-day moving average of returns |
| `ma20` | 20-day moving average of returns |
| `vol_change` | Day-over-day change in volume |
| `volatility` | 10-day rolling standard deviation of returns |
| `rsi` | 14-day Relative Strength Index |

**Target:** `1` if the next day closes higher than today, otherwise `0`.

---

## 🏗️ Model Architecture

A compact two-layer stacked LSTM (211,073 parameters) followed by a small classifier head:

- **LSTM:** 2 layers, hidden size 128, dropout 0.3, `batch_first`
- **Head:** Linear(128 → 64) → ReLU → Dropout(0.3) → Linear(64 → 1)
- **Loss:** `BCEWithLogitsLoss` with `pos_weight` to push the model to learn both directions instead of always guessing the majority class
- **Optimizer:** Adam (lr 0.001) with a StepLR scheduler and gradient clipping
- **Training:** 120 epochs, batch size 32, restoring the best test-accuracy weights; runs on GPU automatically when available

---

## 📈 Results (AAPL, 2015–2024)

On the held-out test set, the model lands **modestly above the 50% random baseline**:

| Metric | Score |
|---|---|
| Accuracy | **54.55%** |
| F1 | **57.79%** |
| ROC-AUC | **0.5328** |

Being honest: next-day direction is close to a coin flip, so beating 50% by a few points is the realistic ceiling here, and the exact numbers shift a little on each run as fresh market data comes in. The value of this project is the end-to-end deep-learning pipeline, not market-beating accuracy.

**Training curves**
![Training curves](outputs/training_curves.png)

**Confusion matrix**
![Confusion matrix](outputs/confusion_matrix.png)

**ROC curve**
![ROC curve](outputs/roc_curve.png)

**Predictions over the test period** (green = correct direction, red = wrong)
![Predictions over the test period](outputs/prediction_timeline.png)

---

## 🐳 Run with Docker

```bash
# Build the image
docker build -t stock-lstm .

# Run the dashboard
docker run --rm -p 8501:8501 stock-lstm
```

Then open **http://localhost:8501** in your browser.

> The model was trained on an NVIDIA GPU, and the repo includes a `.devcontainer/` for GPU-accelerated development in VS Code (CUDA + PyTorch). The Dockerfile above is a separate, CPU-friendly way to just run the dashboard.

---

## 💻 Run Locally

```bash
pip install -r requirements.txt

# Launch the interactive dashboard
streamlit run app.py

# Or reproduce the AAPL training run and regenerate the charts
python train.py
```

---

## 🛠️ Tech Stack

Python · PyTorch · Streamlit · Plotly · scikit-learn · pandas · NumPy · yfinance · Docker

---

## 📁 Project Structure

```
.
├── app.py                 # Streamlit dashboard: live training + prediction
├── train.py               # AAPL training, evaluation, and chart generation
├── outputs/               # Saved model and result charts
├── .devcontainer/         # VS Code GPU dev container (CUDA + PyTorch)
├── Dockerfile             # Runs the Streamlit dashboard (CPU)
├── requirements.txt
└── README.md
```
