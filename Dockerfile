# Stock Direction Predictor (LSTM) — Streamlit dashboard
FROM python:3.11-slim

WORKDIR /app

# Install the CPU build of PyTorch first (much smaller than the default CUDA wheel),
# then the remaining dependencies. Doing torch separately keeps the image lean.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code
COPY app.py train.py ./

# Streamlit serves on 8501
EXPOSE 8501
ENV STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

CMD ["streamlit", "run", "app.py"]
