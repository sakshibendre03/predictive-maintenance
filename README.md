# predictive-maintenance
Real-time Industrial Predictive Maintenance System streaming 6 live sensor metrics into a FastAPI and XGBoost ML pipeline. Predicts 24-hour equipment failure, imputes missing data, detects sensor drift, visualizes live metrics on a Streamlit dashboard, and triggers automated alerts at ≥70% risk via Docker.
# 🏭 Predictive Maintenance Dashboard with Real-Time Alerts

An end-to-end streaming Machine Learning solution that ingests live multi-sensor industrial telemetry, predicts equipment failure within a **24-hour window**, detects sensor calibration drift, visualizes live asset health on an interactive **Streamlit dashboard**, and triggers automated **webhook alerts** before unplanned downtime occurs.

---

## 📁 Project Folder Structure

```text
predictive-maintenance/
├── data/                        # Auto-generated historical labeled dataset
├── models/                      # Auto-generated XGBoost model & drift stats
├── src/
│   ├── __init__.py              # Empty file so Python treats src as a package
│   ├── train.py                 # Generates historical data & trains XGBoost (24h window)
│   ├── api.py                   # FastAPI model serving, drift detection & webhook alerts
│   ├── stream_simulator.py      # Streams 6 live sensors (with drift & missing packets)
│   └── dashboard.py             # Real-time Streamlit dashboard & alert monitor
├── requirements.txt             # Exact dependencies
├── Dockerfile                   # Container image definition
├── docker-compose.yml           # Multi-container orchestration for Docker Desktop
├── RUNBOOK.md                   # Deployment & execution instructions
└── README.md                    # Project overview and documentation
```

---

## ✨ Key Features

* **Multi-Sensor Streaming Ingestion (`src/stream_simulator.py`):** Simulates real-time telemetry across **6 industrial sensors** (`air_temp_k`, `process_temp_k`, `rotational_speed_rpm`, `torque_nm`, `vibration_mm_s`, and `tool_wear_min`) with gradual wear and missing packet dropouts (`NaN`).
* **24-Hour Failure Prediction (`src/train.py`):** Trains an **XGBoost Classifier** with rolling feature engineering to predict machine failure 24 hours in advance.
* **Real-Time Inference & Drift Detection (`src/api.py`):** FastAPI service that handles missing values via sliding-window imputation, flags statistical sensor drift (`> 3.0σ`), and evaluates real-time failure probability.
* **Live Monitoring Dashboard (`src/dashboard.py`):** Streamlit UI displaying live KPIs, dynamic health status banners, failure probability area trends, sensor line charts, and a live triggered alerts log.
* **Automated Webhook Alerts:** Automatically dispatches HTTP webhook alerts (with a 60-second anti-spam cooldown) whenever failure risk reaches **≥ 70%**.
* **Dockerized Architecture:** Orchestrated via `docker-compose.yml` for seamless one-command deployment on Docker Desktop.

---

## 🚀 How to Run (Docker Desktop)

1. Make sure **Docker Desktop** is running on your system.
2. Open a terminal inside the `predictive-maintenance` folder and run:
   ```bash
   docker compose up --build -d
   ```
3. Access the applications in your browser:
   * **Live Dashboard:** `http://localhost:8501`
   * **FastAPI Swagger Docs:** `http://localhost:8000/docs`
4. To stop all running containers:
   ```bash
   docker compose down
   ```

*(For local non-Docker execution steps and troubleshooting, please refer to [`RUNBOOK.md`](./RUNBOOK.md).)*

---

## 🛠️ Tech Stack
* **Programming Language:** Python 3.11
* **Machine Learning:** XGBoost, Scikit-Learn, Pandas, NumPy, Joblib
* **Backend API:** FastAPI, Uvicorn
* **Dashboard UI:** Streamlit
* **DevOps & Containerization:** Docker, Docker Compose

## Outputs
<img width="940" height="505" alt="image" src="https://github.com/user-attachments/assets/3c672244-7b06-4046-a29c-73eb29323009" />
<img width="940" height="505" alt="image" src="https://github.com/user-attachments/assets/1ac4542b-0d0f-4802-a334-bb000f7ead86" />
<img width="943" height="501" alt="image" src="https://github.com/user-attachments/assets/0529c457-a435-4869-9730-615255996690" />

