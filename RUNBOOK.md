# Operational Runbook: Real-Time Predictive Maintenance System

## 1. System Overview
This system ingests live industrial sensor streams across 6 distinct metrics, predicts equipment failure probability within a **24-hour window** using an **XGBoost** classifier, detects statistical sensor drift, and triggers real-time webhook alerts when failure risk reaches **≥ 70%**.

### Architecture Components
* **`src/train.py`**: Generates/loads historical labeled data, engineers rolling features, trains the XGBoost pipeline, and exports `models/xgb_model.pkl` and `models/baseline_stats.json`.
* **`src/api.py`**: FastAPI inference server handling real-time predictions, Z-score drift detection, rolling window state, and webhook alert dispatching.
* **`src/stream_simulator.py`**: Multi-machine telemetry generator simulating normal operation, progressive wear/degradation, and missing sensor packets (`NaN`).
* **`src/dashboard.py`**: Real-time Streamlit monitoring UI displaying live sensor KPIs, 24h failure probability charts, drift warnings, and alert history.

---

## 2. Prerequisites
* **For Local Execution (VS Code):** Python `3.10+`, `pip`
* **For Containerized Execution:** Docker Desktop (`v4.25+`) with Docker Compose enabled
* *(Optional)* A webhook URL (Slack, Microsoft Teams, Discord, or a free test URL from [webhook.site](https://webhook.site))

---

## 3. Deployment Guide

### Method A: Running via Docker Desktop (Recommended for Production)

1. **Start Docker Desktop** and wait until the Docker Engine status shows **Running**.
2. **Open a terminal** inside the `predictive-maintenance/` root directory.
3. *(Optional)* Configure your alert webhook URL:
   * **Windows (PowerShell):**
     ```powershell
     \$env:ALERT_WEBHOOK_URL="https://webhook.site"
     ```
   * **Mac / Linux:**
     ```bash
     export ALERT_WEBHOOK_URL="https://webhook.site"
     ```
4. **Build and launch all containers:**
   ```bash
   docker compose up --build -d
   ```
5. **Verify running containers:**
   ```bash
   docker compose ps
   ```
   Confirm that `pm-inference-api`, `pm-sensor-stream`, and `pm-dashboard` are all in `Up` state.
6. **Access Interfaces:**
   * **Live Dashboard:** `http://localhost:8501`
   * **API Health Check:** `http://localhost:8000/health`
   * **Interactive API Docs:** `http://localhost:8000/docs`
7. **Stop & Clean Up:**
   ```bash
   docker compose down
   ```

---

### Method B: Running Locally in VS Code

1. **Open the `predictive-maintenance` folder** in VS Code and open the Integrated Terminal (`Ctrl + ~`).
2. **Create and activate a virtual environment:**
   * **Windows (PowerShell):**
     ```powershell
     python -m venv venv
     .\venv\Scripts\Activate.ps1
     ```
   * **Mac / Linux:**
     ```bash
     python3 -m venv venv
     source venv/bin/activate
     ```
3. **Install dependencies and train the model:**
   ```bash
   pip install -r requirements.txt
   python -m src.train
   ```
4. **Launch the 3 microservices in 3 separate VS Code terminal tabs** (activate `venv` in each):
   * **Terminal 1 (Inference API):**
     ```bash
     uvicorn src.api:app --host 127.0.0.1 --port 8000
     ```
   * **Terminal 2 (Sensor Data Stream):**
     ```bash
     python -m src.stream_simulator
     ```
   * **Terminal 3 (Streamlit Dashboard):**
     ```bash
     streamlit run src/dashboard.py
     ```
5. **Open Browser:** Navigate to `http://localhost:8501`.

---

## 4. Verification & Demo Checklist
To verify that all evaluation criteria are working properly:
1. Open `http://localhost:8501` and select **`COMPRESSOR-B2`** in the left sidebar.
2. Observe live updates across all **6 sensor KPIs** (`Vibration`, `Torque`, `Process Temp`, `Air Temp`, `RPM`, `Tool Wear`).
3. Confirm that occasional `None` packets display as **`NaN (Imputed)`** without interrupting predictions.
4. Wait ~30–45 seconds as simulated degradation builds up:
   * **Drift Warning Banner** appears when Z-score exceeds `3.0σ`.
   * **Critical Alert Banner** and **Triggered Alerts Table** update when 24h failure probability crosses **`70%`**.

---

## 5. Production Resilience & Troubleshooting

| Scenario / Issue | Root Cause | Built-In Mitigation / Resolution |
| :--- | :--- | :--- |
| **Missing Sensor Values (`None`/`NaN`)** | Network packet drop or faulty PLC sensor | `api.py` uses rolling window fallbacks and passes data through `SimpleImputer(strategy="median")` inside the trained Scikit-Learn pipeline. |
| **Sensor Calibration Drift** | Gradual hardware degradation over time | Live values are checked against `models/baseline_stats.json` using Z-score (`|x - μ| / σ > 3.0`). Retrain `src/train.py` periodically on fresh labeled data. |
| **Alert Spam / Fatigue** | Sustained high risk over consecutive seconds | `api.py` enforces a **60-second cooldown** (`COOLDOWN_SECONDS`) per `machine_id` before sending duplicate webhook alerts. |
| **Dashboard shows "Connecting to API..."** | `stream_simulator.py` or `dashboard.py` started before `api.py` | Wait 3–5 seconds for FastAPI to finish booting, or verify port `8000` is not blocked by another application. |
| **Port `8501` or `8000` Already in Use** | Existing background Python or Docker process | Run `docker compose down` or terminate the conflicting local process before restarting. |

---

## 6. Model Retraining Procedure
Whenever new labeled historical maintenance logs become available:
1. Replace or append records in `data/historical_sensor_data.csv`.
2. Re-run training:
   ```bash
   python -m src.train
   ```
3. Restart the inference service (`docker compose restart inference-api` or restart `uvicorn`) to load the updated `models/xgb_model.pkl`.
