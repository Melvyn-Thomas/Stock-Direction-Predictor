import streamlit as st
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, f1_score
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")
 
st.set_page_config(
    page_title="Stock Direction Predictor",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)
 
st.markdown("""
<style>
    .main { background-color: #0E1117; }
    .section-title {
        font-size: 1.3rem; font-weight: 700; color: #e2e8f0;
        margin-bottom: 15px; padding-bottom: 8px;
        border-bottom: 2px solid #3d4266;
    }
    .prediction-up {
        background: linear-gradient(135deg, #064e3b, #065f46);
        border: 2px solid #10b981; border-radius: 16px;
        padding: 30px; text-align: center;
    }
    .prediction-down {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        border: 2px solid #ef4444; border-radius: 16px;
        padding: 30px; text-align: center;
    }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e2130, #2d3250);
        border-radius: 10px; padding: 15px;
        border: 1px solid #3d4266;
    }
</style>
""", unsafe_allow_html=True)
 
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
 
COMPANY_MAP = {
    "apple": "AAPL", "apple inc": "AAPL",
    "microsoft": "MSFT", "microsoft corporation": "MSFT",
    "google": "GOOGL", "alphabet": "GOOGL", "alphabet inc": "GOOGL",
    "tesla": "TSLA", "tesla inc": "TSLA",
    "amazon": "AMZN", "amazon.com": "AMZN",
    "meta": "META", "facebook": "META", "meta platforms": "META",
    "nvidia": "NVDA", "nvidia corporation": "NVDA",
    "netflix": "NFLX",
    "reliance": "RELIANCE.NS", "reliance industries": "RELIANCE.NS",
    "tata consultancy": "TCS.NS", "tcs": "TCS.NS",
    "infosys": "INFY",
    "jpmorgan": "JPM", "jp morgan": "JPM",
    "walmart": "WMT",
    "disney": "DIS",
    "adobe": "ADBE",
    "intel": "INTC",
    "amd": "AMD", "advanced micro devices": "AMD",
    "uber": "UBER",
    "airbnb": "ABNB",
    "spotify": "SPOT",
}
 
def resolve_ticker(user_input):
    cleaned = user_input.strip().lower()
    if cleaned in COMPANY_MAP:
        ticker = COMPANY_MAP[cleaned]
    else:
        matched = None
        for key, val in COMPANY_MAP.items():
            if cleaned in key or key in cleaned:
                matched = val
                break
        ticker = matched if matched else user_input.strip().upper()
    try:
        info = yf.Ticker(ticker).info
        name = info.get("longName") or info.get("shortName") or ticker
        return ticker, name
    except:
        return ticker, ticker
 
SEQ_LEN     = 20
HIDDEN_SIZE = 128
NUM_LAYERS  = 2
DROPOUT     = 0.3
EPOCHS      = 120
BATCH_SIZE  = 32
LR          = 0.001
TEST_SPLIT  = 0.2
feature_cols = ["return", "hl_range", "oc_range", "ma5", "ma20",
                "vol_change", "volatility", "rsi"]
 
class StockLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=len(feature_cols), hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS, batch_first=True, dropout=DROPOUT
        )
        self.classifier = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 64), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(64, 1)
        )
    def forward(self, x):
        h0 = torch.zeros(NUM_LAYERS, x.size(0), HIDDEN_SIZE).to(DEVICE)
        c0 = torch.zeros(NUM_LAYERS, x.size(0), HIDDEN_SIZE).to(DEVICE)
        out, _ = self.lstm(x, (h0, c0))
        return self.classifier(out[:, -1, :])
 
def engineer_features(raw):
    close_vals = raw["Close"].values.flatten()
    df = pd.DataFrame(index=raw.index)
    df["target"]     = (pd.Series(close_vals, index=raw.index).shift(-1) >
                        pd.Series(close_vals, index=raw.index)).astype(int)
    df["return"]     = raw["Close"].pct_change()
    df["hl_range"]   = (raw["High"] - raw["Low"]) / raw["Close"]
    df["oc_range"]   = (raw["Close"] - raw["Open"]) / raw["Open"]
    df["ma5"]        = df["return"].rolling(5).mean()
    df["ma20"]       = df["return"].rolling(20).mean()
    df["vol_change"] = raw["Volume"].pct_change()
    df["volatility"] = df["return"].rolling(10).std()
    gain = df["return"].clip(lower=0).rolling(14).mean()
    loss = (-df["return"].clip(upper=0)).rolling(14).mean().replace(0, 1e-9)
    df["rsi"] = 100 - (100 / (1 + gain / loss))
    df.dropna(inplace=True)
    df = df.iloc[:-1]
    return df, close_vals
 
def build_sequences(X, y, seq_len):
    Xs, ys = [], []
    for i in range(seq_len, len(X)):
        Xs.append(X[i-seq_len:i])
        ys.append(y[i])
    return np.array(Xs), np.array(ys)
 
def train_model(ticker, start, end, progress_bar, status_text):
    status_text.text(f"📥 Downloading {ticker} data...")
    raw = yf.download(ticker, start=start, end=end, progress=False)
    raw.columns = [c[0] if isinstance(c, tuple) else c for c in raw.columns]
    raw = raw[["Open","High","Low","Close","Volume"]].dropna()
 
    if len(raw) < 100:
        return None, None, None, None, None, None, "Not enough data for this ticker."
 
    df, close_vals = engineer_features(raw)
    scaler = MinMaxScaler(feature_range=(-1, 1))
    X_sc   = scaler.fit_transform(df[feature_cols].values)
    y_all  = df["target"].values
    X, y   = build_sequences(X_sc, y_all, SEQ_LEN)
    split  = int(len(X) * (1 - TEST_SPLIT))
 
    X_train = torch.tensor(X[:split], dtype=torch.float32).to(DEVICE)
    X_test  = torch.tensor(X[split:], dtype=torch.float32).to(DEVICE)
    y_train = torch.tensor(y[:split], dtype=torch.float32).unsqueeze(1).to(DEVICE)
    y_test  = torch.tensor(y[split:], dtype=torch.float32).unsqueeze(1).to(DEVICE)
 
    up_days   = int(df["target"].sum())
    down_days = len(df) - up_days
    pos_weight = torch.tensor([down_days / up_days]).to(DEVICE)
 
    model     = StockLSTM().to(DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=40, gamma=0.5)
 
    best_acc, best_weights = 0.0, None
    train_accs, test_accs  = [], []
 
    status_text.text(f"🚀 Training on {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}...")
 
    for epoch in range(EPOCHS):
        model.train()
        correct, total = 0, 0
        indices = torch.randperm(len(X_train))
        for i in range(0, len(X_train), BATCH_SIZE):
            idx    = indices[i:i+BATCH_SIZE]
            xb, yb = X_train[idx], y_train[idx]
            optimizer.zero_grad()
            logits = model(xb)
            loss   = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            preds   = (torch.sigmoid(logits) > 0.5).float()
            correct += (preds == yb).sum().item()
            total   += yb.size(0)
        scheduler.step()
        train_accs.append(correct / total)
 
        model.eval()
        with torch.no_grad():
            tp   = (torch.sigmoid(model(X_test)) > 0.5).float()
            tacc = (tp == y_test).float().mean().item()
        test_accs.append(tacc)
 
        if tacc > best_acc:
            best_acc     = tacc
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
 
        progress_bar.progress((epoch + 1) / EPOCHS)
 
    model.load_state_dict(best_weights)
    status_text.text("✅ Done!")
 
    model.eval()
    with torch.no_grad():
        probs  = torch.sigmoid(model(X_test)).cpu().numpy().flatten()
        preds  = (probs > 0.5).astype(int)
        y_true = y_test.cpu().numpy().flatten().astype(int)
 
    acc = accuracy_score(y_true, preds)
    f1  = f1_score(y_true, preds, zero_division=0)
    fpr, tpr, _ = roc_curve(y_true, probs)
    roc_auc = auc(fpr, tpr)
 
    dates      = df.index[SEQ_LEN:]
    test_dates = dates[split:]
 
    return model, scaler, df, raw, close_vals, {
        "acc": acc, "f1": f1, "roc_auc": roc_auc,
        "probs": probs, "preds": preds, "y_true": y_true,
        "test_dates": test_dates, "split": split,
        "train_accs": train_accs, "test_accs": test_accs,
    }, None
 
def predict_for_date(model, scaler, df, target_date):
    X_sc   = scaler.transform(df[feature_cols].values)
    dates  = df.index
    target = pd.Timestamp(target_date)
    valid  = dates[dates <= target]
    if len(valid) < SEQ_LEN:
        return None, None, None
    end_idx = df.index.get_loc(valid[-1])
    if end_idx < SEQ_LEN:
        return None, None, None
    seq = X_sc[end_idx - SEQ_LEN + 1: end_idx + 1]
    if len(seq) < SEQ_LEN:
        return None, None, None
    seq_t = torch.tensor(seq[np.newaxis,:,:], dtype=torch.float32).to(DEVICE)
    model.eval()
    with torch.no_grad():
        prob = torch.sigmoid(model(seq_t)).cpu().numpy()[0][0]
    direction  = "UP ↑" if prob > 0.5 else "DOWN ↓"
    confidence = prob if prob > 0.5 else (1 - prob)
    return direction, confidence, valid[-1]
 
# ══════════════════════════════════════════════════════════════════════════════
# UI
# ══════════════════════════════════════════════════════════════════════════════
 
st.markdown("# 📈 Stock Direction Predictor")
st.markdown("### LSTM Neural Network — MSc Data Science Project")
st.markdown("*By Melvyn Thomas*")
st.markdown("---")
 
with st.sidebar:
    st.markdown("## 🔍 Stock Search")
    company_input = st.text_input("Company name or ticker", value="Apple",
                                   placeholder="e.g. Apple, Tesla, MSFT, Reliance...")
    if company_input:
        ticker, company_name = resolve_ticker(company_input)
        st.success(f"**{company_name}**\nTicker: `{ticker}`")
    else:
        ticker, company_name = "AAPL", "Apple Inc."
 
    st.markdown("---")
    st.markdown("## 📅 Training Period")
    start_date = st.date_input("From", value=pd.to_datetime("2015-01-01"))
    end_date   = st.date_input("To",   value=pd.to_datetime("2024-12-31"))
 
    st.markdown("---")
    st.markdown("## 🎯 Predict for Date")
    pred_date = st.date_input("Select date to predict",
                               value=pd.to_datetime("2024-12-27"),
                               help="Model uses 20 trading days before this date")
 
    train_btn = st.button("🚀 Train & Predict", type="primary", use_container_width=True)
 
    st.markdown("---")
    st.markdown("### 🖥️ Hardware")
    if torch.cuda.is_available():
        st.success(f"✅ {torch.cuda.get_device_name(0)}")
    else:
        st.warning("CPU only")
 
    st.markdown("---")
    st.markdown("""
**How to use:**
1. Type any company name or ticker
2. Set training date range
3. Pick a date to predict
4. Click **Train & Predict**
 
Model trains fresh on your GPU
for whatever stock you choose.
    """)
 
# ── TRAINING ──────────────────────────────────────────────────────────────────
if train_btn:
    pb  = st.progress(0)
    stx = st.empty()
    model, scaler, df, raw, close_vals, results, error = train_model(
        ticker, str(start_date), str(end_date), pb, stx
    )
    if error:
        st.error(error)
        st.stop()
    pb.empty(); stx.empty()
    st.session_state.update({
        "model": model, "scaler": scaler, "df": df,
        "raw": raw, "close_vals": close_vals, "results": results,
        "ticker": ticker, "company_name": company_name, "pred_date": pred_date
    })
 
# ── DISPLAY ───────────────────────────────────────────────────────────────────
if "model" in st.session_state:
    model      = st.session_state["model"]
    scaler     = st.session_state["scaler"]
    df         = st.session_state["df"]
    raw        = st.session_state["raw"]
    close_vals = st.session_state["close_vals"]
    results    = st.session_state["results"]
    tkr        = st.session_state["ticker"]
    cname      = st.session_state["company_name"]
    p_date     = st.session_state["pred_date"]
 
    # Metric cards
    m1,m2,m3,m4,m5 = st.columns(5)
    with m1: st.metric("Accuracy",     f"{results['acc']*100:.2f}%", "vs 50% random")
    with m2: st.metric("ROC-AUC",      f"{results['roc_auc']:.4f}",  "vs 0.50 baseline")
    with m3: st.metric("F1 Score",     f"{results['f1']*100:.2f}%")
    with m4: st.metric("Training Days",f"{len(df):,}")
    with m5: st.metric("GPU", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
 
    st.markdown("---")
 
    # Prediction
    st.markdown(f'<p class="section-title">🔮 Prediction — {cname} ({tkr}) on {p_date}</p>',
                unsafe_allow_html=True)
 
    direction, confidence, actual_date = predict_for_date(model, scaler, df, p_date)
 
    pred_col, info_col = st.columns([1, 2])
    with pred_col:
        if direction:
            is_up     = "UP" in direction
            box_class = "prediction-up" if is_up else "prediction-down"
            color     = "#10b981" if is_up else "#ef4444"
            st.markdown(f"""
            <div class="{box_class}">
                <p style="color:{color};font-size:.95rem;font-weight:600;margin:0;">PREDICTED DIRECTION</p>
                <p style="color:{color};font-size:3.5rem;font-weight:900;margin:10px 0;">{direction}</p>
                <p style="color:#d1fae5;font-size:1.1rem;margin:0;">Confidence: {confidence*100:.1f}%</p>
                <p style="color:#9ca3af;font-size:.8rem;margin-top:10px;">
                    Based on 20 days before {actual_date.strftime('%Y-%m-%d')}
                </p>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.warning("Not enough data before selected date. Choose a later date.")
 
    with info_col:
        raw_before = raw[raw.index <= pd.Timestamp(p_date)]
        if len(raw_before) >= 2:
            latest    = raw_before.iloc[-1]
            prev      = raw_before.iloc[-2]
            chg       = (float(latest["Close"]) - float(prev["Close"])) / float(prev["Close"]) * 100
            i1,i2,i3  = st.columns(3)
            with i1: st.metric(f"Close {raw_before.index[-1].strftime('%b %d')}",
                               f"${float(latest['Close']):.2f}", f"{chg:+.2f}%")
            df_before = df[df.index <= pd.Timestamp(p_date)]
            if len(df_before) > 0:
                rsi_val = float(df_before["rsi"].iloc[-1])
                with i2: st.metric("RSI (14-day)", f"{rsi_val:.1f}",
                                   "Overbought" if rsi_val>70 else ("Oversold" if rsi_val<30 else "Neutral"))
                with i3: st.metric("10-day Volatility",
                                   f"{float(df_before['volatility'].iloc[-1])*100:.2f}%")
 
        recent = raw_before["Close"].tail(30)
        fig_m = go.Figure()
        fig_m.add_trace(go.Scatter(x=recent.index, y=recent.values.flatten(),
                                    mode="lines+markers",
                                    line=dict(color="#4A90D9", width=2),
                                    marker=dict(size=4)))
        fig_m.add_vline(x=raw_before.index[-1].timestamp() * 1000, line_dash="dash",
                line_color="#F59E0B", annotation_text="📍 Predict from here")
        fig_m.update_layout(height=170, margin=dict(l=0,r=0,t=10,b=0),
                             paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                             xaxis=dict(showgrid=False,color="#9ca3af"),
                             yaxis=dict(showgrid=True,gridcolor="#2d3250",color="#9ca3af"),
                             showlegend=False)
        st.plotly_chart(fig_m, use_container_width=True)
 
    st.markdown("---")
 
    # Charts
    st.markdown(f'<p class="section-title">📊 {cname} — Price History & Indicators</p>',
                unsafe_allow_html=True)
 
    t1,t2,t3,t4 = st.tabs(["📈 Price + MAs","📉 RSI","📊 Volume","🎯 Prediction Timeline"])
 
    with t1:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=raw.index, y=raw["Close"].values.flatten(),
                                  name="Close", line=dict(color="#FFFFFF",width=1.5)))
        for w,c,d in [(5,"#F59E0B","dot"),(20,"#4A90D9","solid"),(50,"#E74C3C","solid")]:
            ma = raw["Close"].rolling(w).mean()
            fig.add_trace(go.Scatter(x=raw.index, y=ma.values.flatten(),
                                      name=f"MA{w}", line=dict(color=c,width=1.2,dash=d)))
        fig.add_vline(x=pd.Timestamp(p_date).timestamp() * 1000, line_dash="dash",
                      line_color="#F59E0B", annotation_text=f"📍 {p_date}")
        fig.update_layout(title=f"{tkr} — Close Price with Moving Averages",
                           paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                           font=dict(color="#e2e8f0"), height=420,
                           xaxis=dict(showgrid=True,gridcolor="#2d3250"),
                           yaxis=dict(showgrid=True,gridcolor="#2d3250",title="Price (USD)"),
                           legend=dict(bgcolor="#2d3250"))
        st.plotly_chart(fig, use_container_width=True)
 
    with t2:
        fig_r = go.Figure()
        fig_r.add_trace(go.Scatter(x=df.index, y=df["rsi"].values,
                                    name="RSI", line=dict(color="#A78BFA",width=1.5)))
        fig_r.add_hline(y=70, line_dash="dash", line_color="#EF4444",
                         annotation_text="Overbought (70)")
        fig_r.add_hline(y=30, line_dash="dash", line_color="#10B981",
                         annotation_text="Oversold (30)")
        fig_r.add_vline(x=pd.Timestamp(p_date).timestamp() * 1000, line_dash="dash",
                        line_color="#F59E0B", annotation_text=f"📍 {p_date}")
        fig_r.update_layout(title=f"{tkr} — 14-Day RSI",
                             paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                             font=dict(color="#e2e8f0"), height=380,
                             xaxis=dict(showgrid=True,gridcolor="#2d3250"),
                             yaxis=dict(showgrid=True,gridcolor="#2d3250",
                                        title="RSI",range=[0,100]))
        st.plotly_chart(fig_r, use_container_width=True)
 
    with t3:
        colors = ["#10B981" if float(c)>=float(o) else "#EF4444"
                  for c,o in zip(raw["Close"].values.flatten(),raw["Open"].values.flatten())]
        fig_v = go.Figure()
        fig_v.add_trace(go.Bar(x=raw.index, y=raw["Volume"].values.flatten(),
                                marker_color=colors, opacity=0.8))
        fig_v.update_layout(title=f"{tkr} — Daily Volume",
                             paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                             font=dict(color="#e2e8f0"), height=380,
                             xaxis=dict(showgrid=False),
                             yaxis=dict(showgrid=True,gridcolor="#2d3250",title="Volume"))
        st.plotly_chart(fig_v, use_container_width=True)
 
    with t4:
        split      = results["split"]
        test_dates = results["test_dates"]
        preds_a    = results["preds"]
        y_true_a   = results["y_true"]
        tc = close_vals[split+SEQ_LEN: split+SEQ_LEN+len(y_true_a)]
        pd2 = test_dates[:len(tc)]
        cor = preds_a == y_true_a
        fig_p = go.Figure()
        fig_p.add_trace(go.Scatter(x=pd2, y=tc, name="Price",
                                    line=dict(color="#6B7280",width=1.5)))
        fig_p.add_trace(go.Scatter(x=pd2[cor], y=tc[cor], mode="markers",
                                    name="Correct ✓", marker=dict(color="#10B981",size=6)))
        fig_p.add_trace(go.Scatter(x=pd2[~cor], y=tc[~cor], mode="markers",
                                    name="Wrong ✗", marker=dict(color="#EF4444",size=6)))
        fig_p.update_layout(
            title=f"{tkr} — Test Predictions | Accuracy: {results['acc']*100:.2f}%",
            paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
            font=dict(color="#e2e8f0"), height=400,
            xaxis=dict(showgrid=True,gridcolor="#2d3250"),
            yaxis=dict(showgrid=True,gridcolor="#2d3250",title="Price (USD)"))
        st.plotly_chart(fig_p, use_container_width=True)
 
    st.markdown("---")
 
    # Evaluation
    st.markdown('<p class="section-title">🧠 Model Evaluation</p>', unsafe_allow_html=True)
    e1,e2,e3 = st.columns(3)
 
    with e1:
        cm = confusion_matrix(results["y_true"], results["preds"])
        fig_cm = go.Figure(go.Heatmap(z=cm,
            x=["Pred DOWN","Pred UP"], y=["Actual DOWN","Actual UP"],
            colorscale="Blues", showscale=False,
            text=cm, texttemplate="%{text}", textfont=dict(size=26,color="white")))
        fig_cm.update_layout(title="Confusion Matrix",
                              paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                              font=dict(color="#e2e8f0"), height=340)
        st.plotly_chart(fig_cm, use_container_width=True)
 
    with e2:
        fpr,tpr,_ = roc_curve(results["y_true"], results["probs"])
        fig_roc = go.Figure()
        fig_roc.add_trace(go.Scatter(x=fpr,y=tpr,
            name=f"LSTM (AUC={results['roc_auc']:.3f})",
            line=dict(color="#4A90D9",width=2.5),
            fill="tozeroy", fillcolor="rgba(74,144,217,0.1)"))
        fig_roc.add_trace(go.Scatter(x=[0,1],y=[0,1],name="Random",
                                      line=dict(color="gray",dash="dash")))
        fig_roc.update_layout(title="ROC Curve",
                               paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                               font=dict(color="#e2e8f0"), height=340,
                               xaxis=dict(title="FPR",showgrid=True,gridcolor="#2d3250"),
                               yaxis=dict(title="TPR",showgrid=True,gridcolor="#2d3250"))
        st.plotly_chart(fig_roc, use_container_width=True)
 
    with e3:
        fig_ac = go.Figure()
        fig_ac.add_trace(go.Scatter(y=[a*100 for a in results["train_accs"]],
                                     name="Train", line=dict(color="#4A90D9",width=2)))
        fig_ac.add_trace(go.Scatter(y=[a*100 for a in results["test_accs"]],
                                     name="Test", line=dict(color="#E74C3C",width=2)))
        fig_ac.add_hline(y=50, line_dash="dash", line_color="gray",
                          annotation_text="Random (50%)")
        fig_ac.update_layout(title="Training Accuracy Curve",
                              paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                              font=dict(color="#e2e8f0"), height=340,
                              xaxis=dict(title="Epoch",showgrid=True,gridcolor="#2d3250"),
                              yaxis=dict(title="Accuracy (%)",showgrid=True,gridcolor="#2d3250"))
        st.plotly_chart(fig_ac, use_container_width=True)
 
    st.markdown("---")
 
    # Feature correlation
    st.markdown('<p class="section-title">📐 Feature Correlation with Price Direction</p>',
                unsafe_allow_html=True)
    corr = df[feature_cols].corrwith(df["target"]).abs().sort_values(ascending=True)
    fig_f = go.Figure(go.Bar(x=corr.values, y=corr.index, orientation="h",
                              marker=dict(color=corr.values,colorscale="Blues",showscale=False)))
    fig_f.update_layout(title="Which features matter most?",
                         paper_bgcolor="#1e2130", plot_bgcolor="#1e2130",
                         font=dict(color="#e2e8f0"), height=320,
                         xaxis=dict(title="Absolute Correlation",showgrid=True,gridcolor="#2d3250"),
                         yaxis=dict(showgrid=False))
    st.plotly_chart(fig_f, use_container_width=True)
 
else:
    st.info("👈 Enter a company name in the sidebar and click **Train & Predict** to begin.")
    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown("""
### 🔍 Search Any Stock
Type a company name like **Apple**, **Tesla**,
**Reliance**, or any ticker directly.
        """)
    with c2:
        st.markdown("""
### 🚀 GPU-Accelerated Training
LSTM trains fresh on your **RTX 5070**
for whichever stock you choose — ~30 seconds.
        """)
    with c3:
        st.markdown("""
### 🎯 Predict Any Date
Choose any historical date and the model
predicts direction using 20 prior trading days.
        """)
 
st.markdown("""
<div style="text-align:center;color:#6b7280;padding:20px 0;font-size:.85rem;">
MSc Data Science · Melvyn Thomas (IAR/15668) · Institute of Advanced Research · Academic Year 2024–26
</div>
""", unsafe_allow_html=True)
 
