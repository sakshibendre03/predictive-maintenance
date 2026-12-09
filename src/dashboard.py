import os
import time
import requests
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Predictive Maintenance Dashboard", layout="wide")
st.title("🏭 Real-Time Predictive Maintenance & Alerting Dashboard")

with st.sidebar:
    st.header("Monitoring Controls")
    selected_machine = st.selectbox("Select Equipment", ["COMPRESSOR-B2", "TURBINE-A1"])
    auto_refresh = st.toggle("Live Stream Auto-Refresh", value=True)
    st.divider()
    st.markdown(
        "**Alert Rule:**\n"
        "- Failure Horizon: `24 Hours`\n"
        "- Probability Threshold: `≥ 70%`\n"
        "- Drift Detection: `> 3.0σ Z-Score`"
    )

placeholder = st.empty()

while True:
    try:
        data = requests.get(f"{API_URL}/telemetry", timeout=2).json()
        stream = data.get("stream", [])
        alerts = data.get("alerts", [])
    except requests.RequestException:
        st.warning("Connecting to Inference API... Make sure `api.py` and `stream_simulator.py` are running.")
        time.sleep(2)
        continue

    with placeholder.container():
        machine_records = [r for r in stream if r["machine_id"] == selected_machine]

        if not machine_records:
            st.info(f"Waiting for incoming sensor stream for {selected_machine}...")
        else:
            df = pd.DataFrame(machine_records)
            df["time"] = pd.to_datetime(df["timestamp"]).dt.strftime("%H:%M:%S")
            latest = machine_records[-1]

            # Top Alert Banner
            if latest["alert_triggered"]:
                st.error(
                    f"🚨 CRITICAL ALERT: **{selected_machine}** 24-Hour Failure Probability is "
                    f"**{latest['failure_probability']:.1%}**! Immediate maintenance required."
                )
            elif latest["drifted_sensors"]:
                st.warning(
                    f"⚠️ SENSOR DRIFT DETECTED on **{selected_machine}**: "
                    f"`{', '.join(latest['drifted_sensors'])}`"
                )
            else:
                st.success(
                    f"✅ HEALTHY: **{selected_machine}** operating within normal parameters "
                    f"(24h Risk: {latest['failure_probability']:.1%})"
                )

            # 6 Live Sensor & Prediction KPIs
            c1, c2, c3, c4, c5, c6 = st.columns(6)
            c1.metric("24h Failure Risk", f"{latest['failure_probability']:.1%}")
            c2.metric("Vibration (mm/s)", latest["vibration_mm_s"] if latest["vibration_mm_s"] is not None else "NaN (Imputed)")
            c3.metric("Torque (Nm)", latest["torque_nm"])
            c4.metric("Process Temp (K)", latest["process_temp_k"])
            c5.metric("Speed (RPM)", latest["rotational_speed_rpm"])
            c6.metric("Tool Wear (min)", latest["tool_wear_min"])

            # Live Visualizations
            col1, col2 = st.columns(2)
            with col1:
                st.subheader("24-Hour Failure Probability Trend")
                st.area_chart(df.set_index("time")["failure_probability"], color="#ff4b4b")
            with col2:
                st.subheader("Rolling Vibration & Torque Telemetry")
                st.line_chart(df.set_index("time")[["vib_rolling_mean", "torque_nm"]])

        # Real-Time Alert Log Table
        st.subheader("Triggered Maintenance Alerts (Threshold ≥ 70%)")
        if alerts:
            st.dataframe(pd.DataFrame(alerts), use_container_width=True)
        else:
            st.caption("No threshold breaches recorded yet.")

    if not auto_refresh:
        break
    time.sleep(1.2)
