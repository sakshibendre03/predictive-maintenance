import os
import time
import random
import requests
import numpy as np
from datetime import datetime, timezone

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
MACHINES = ["TURBINE-A1", "COMPRESSOR-B2"]

def generate_reading(machine_id: str, step: int) -> dict:
    # Simulate progressive degradation cycle on COMPRESSOR-B2
    drift = 0.0
    if machine_id == "COMPRESSOR-B2":
        cycle = step % 75
        drift = max(0.0, (cycle - 25) * 0.05)

    # Simulate 4% sensor packet dropout (missing values)
    vib = None if random.random() < 0.04 else round(np.random.normal(2.5 + drift, 0.25), 3)

    return {
        "machine_id": machine_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "air_temp_k": round(np.random.normal(298.5 + drift * 0.8, 0.5), 2),
        "process_temp_k": round(np.random.normal(308.8 + drift * 2.2, 0.6), 2),
        "rotational_speed_rpm": int(np.random.normal(1500 - drift * 50, 20)),
        "torque_nm": round(np.random.normal(40.0 + drift * 7.5, 2.0), 2),
        "vibration_mm_s": vib,
        "tool_wear_min": (step * 3) % 250,
    }

if __name__ == "__main__":
    print(f"Connecting to Inference API at {API_URL}...")
    step = 0
    while True:
        for m_id in MACHINES:
            payload = generate_reading(m_id, step)
            try:
                res = requests.post(f"{API_URL}/ingest", json=payload, timeout=2).json()
                print(
                    f"[{m_id}] Risk: {res['failure_probability']:.1%} | "
                    f"Vib: {payload['vibration_mm_s']} | Alert: {res['alert_triggered']}"
                )
            except requests.RequestException:
                print("Waiting for API server to start...")
        step += 1
        time.sleep(1.2)
