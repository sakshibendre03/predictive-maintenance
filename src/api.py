import os
import json
import time
import joblib
import requests
import numpy as np
import pandas as pd
from collections import deque, defaultdict
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Optional, List
from src.train import RAW_SENSORS, FEATURES, train_and_export

# Auto-train on first boot if artifacts don't exist yet
if not os.path.exists("models/xgb_model.pkl"):
    train_and_export()

app = FastAPI(title="Predictive Maintenance Inference & Alert API")
model = joblib.load("models/xgb_model.pkl")

with open("models/baseline_stats.json") as f:
    BASELINE_STATS = json.load(f)

ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "0.70"))
WEBHOOK_URL = os.getenv("ALERT_WEBHOOK_URL", "")
COOLDOWN_SECONDS = 60

# In-memory state for live dashboard & sliding windows
rolling_windows = defaultdict(lambda: deque(maxlen=5))
live_stream_log = deque(maxlen=100)
alert_history: List[dict] = []
last_alert_timestamp = {}

class SensorPacket(BaseModel):
    machine_id: str
    timestamp: str
    air_temp_k: Optional[float]
    process_temp_k: Optional[float]
    rotational_speed_rpm: Optional[float]
    torque_nm: Optional[float]
    vibration_mm_s: Optional[float]
    tool_wear_min: Optional[float]

def check_sensor_drift(record: dict) -> List[str]:
    drifted = []
    for sensor in RAW_SENSORS:
        val = record.get(sensor)
        if val is not None:
            z_score = abs(val - BASELINE_STATS[sensor]["mean"]) / BASELINE_STATS[sensor]["std"]
            if z_score > 3.0:
                drifted.append(sensor)
    return drifted

def fire_webhook_alert(alert_data: dict):
    if not WEBHOOK_URL:
        print(f"[ALERT LOGGED - NO WEBHOOK URL SET] {alert_data}")
        return

    payload = {
        "text": (
            f"🚨 *CRITICAL PREDICTIVE MAINTENANCE ALERT* 🚨\n"
            f"• *Machine:* `{alert_data['machine_id']}`\n"
            f"• *24h Failure Probability:* `{alert_data['failure_probability']:.1%}`\n"
            f"• *Drifted Sensors:* `{', '.join(alert_data['drifted_sensors']) or 'None'}`\n"
            f"• *Timestamp:* `{alert_data['timestamp']}`"
        )
    }
    try:
        requests.post(WEBHOOK_URL, json=payload, timeout=3)
        print(f"[WEBHOOK SENT] Alert dispatched for {alert_data['machine_id']}")
    except requests.RequestException as e:
        print(f"[WEBHOOK FAILED] {e}")

@app.post("/ingest")
def ingest_and_predict(packet: SensorPacket):
    rec = packet.model_dump()
    win = rolling_windows[packet.machine_id]
    win.append(rec)

    # Real-time rolling feature calculation with missing-value resilience
    vibs = [x["vibration_mm_s"] for x in win if x["vibration_mm_s"] is not None]
    air_t = rec["air_temp_k"] if rec["air_temp_k"] is not None else BASELINE_STATS["air_temp_k"]["mean"]
    proc_t = rec["process_temp_k"] if rec["process_temp_k"] is not None else BASELINE_STATS["process_temp_k"]["mean"]

    rec["temp_delta_k"] = round(proc_t - air_t, 2)
    rec["vib_rolling_mean"] = round(float(np.mean(vibs)), 3) if vibs else BASELINE_STATS["vibration_mm_s"]["mean"]

    X_live = pd.DataFrame([rec])[FEATURES]
    prob = float(model.predict_proba(X_live)[0][1])
    drifted = check_sensor_drift(rec)
    alert_triggered = prob >= ALERT_THRESHOLD

    if alert_triggered:
        now = time.time()
        if now - last_alert_timestamp.get(packet.machine_id, 0) >= COOLDOWN_SECONDS:
            last_alert_timestamp[packet.machine_id] = now
            alert_entry = {
                "timestamp": packet.timestamp,
                "machine_id": packet.machine_id,
                "failure_probability": round(prob, 4),
                "drifted_sensors": drifted,
                "status": "WEBHOOK_DISPATCHED" if WEBHOOK_URL else "LOGGED_LOCALLY",
            }
            alert_history.insert(0, alert_entry)
            del alert_history[30:]
            fire_webhook_alert(alert_entry)

    enriched = {
        **rec,
        "failure_probability": round(prob, 4),
        "alert_triggered": alert_triggered,
        "drifted_sensors": drifted,
    }
    live_stream_log.append(enriched)
    return enriched

@app.get("/telemetry")
def get_telemetry():
    return {
        "stream": list(live_stream_log),
        "alerts": alert_history,
    }

@app.get("/health")
def health_check():
    return {"status": "ok"}
