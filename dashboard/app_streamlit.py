"""Presentation Layer — BrainPause wellness dashboard (Streamlit).

DISPLAY RULES
-------------
    1. **Data origin is always visible**: a fixed band at the top states
       LIVE DEVICE / REPLAY OF RECORDED SESSION / SIMULATED SIGNAL, read from
       the received message (``meta.tag``) or, as a fallback, from the gateway
       config — see ``dashboard/view_model.py`` for the contract.
    2. **Model disclaimer**: the band also states that the model is not
       validated and that this is a research prototype.
    3. **Signal quality is honest**: the chip shows "not measured" when the
       source does not report contact/motion quality.
    4. **No absolute scores on screen**: probabilities only drive the
       qualitative state (Steady / Lower vigilance / No reliable signal).
    5. **Calm prompt**: a dismissible "Pause suggested" card, no sound.
    6. **Wellness wording**: session, signal, pause suggestion.  No
       diagnostic or clinical-alert language.
"""

import json
import logging
import queue
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is in sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import yaml

from src.config_loader import load_config
from dashboard.view_model import (
    MODEL_DISCLAIMER,
    inspector_view,
    parse_fhir_observation as _parse_observation,
    resolve_origin,
    signal_quality_indicator,
)

logger = logging.getLogger("BrainPauseDashboard")

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


class _MqttSharedState:
    """Thread-safe singleton container for MQTT state surviving Streamlit reruns."""

    def __init__(self):
        self.message_queue: queue.Queue = queue.Queue()
        self.is_connected: bool = False
        self.client = None


@st.cache_resource
def _get_shared_state() -> _MqttSharedState:
    """Instantiates and caches the shared MQTT background state."""
    return _MqttSharedState()


def parse_fhir_observation(payload_str: str, drop_threshold: float = 0.70) -> Dict[str, Any]:
    """Backward-compatible wrapper; logic lives in ``dashboard.view_model``."""
    return _parse_observation(payload_str, drop_threshold=drop_threshold)


def _load_raw_config() -> Dict[str, Any]:
    """Raw YAML (keeps sections the typed config does not model, e.g. ``source:``)."""
    try:
        with open(_CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _render_origin_band(origin: Dict[str, Any]) -> None:
    """Fixed, full-width band stating data origin and model status."""
    st.markdown(
        f"""
        <style>
        header[data-testid="stHeader"] {{ display: none; }}
        .block-container {{ padding-top: 5.2rem; }}
        .bp-origin-band {{
            position: fixed; top: 0; left: 0; right: 0; z-index: 1000001;
            background: {origin["bg"]}; color: {origin["fg"]};
            padding: 0.45rem 1rem; text-align: center;
            font-family: system-ui, sans-serif; line-height: 1.25;
            box-shadow: 0 2px 6px rgba(0,0,0,0.35);
        }}
        .bp-origin-band .bp-origin {{ font-size: 1.15rem; font-weight: 800; letter-spacing: 0.06em; }}
        .bp-origin-band .bp-sub {{ font-size: 0.8rem; opacity: 0.95; }}
        </style>
        <div class="bp-origin-band" role="status" aria-live="polite" data-origin="{origin["code"]}">
          <div class="bp-origin">{origin["label"]}</div>
          <div class="bp-sub">{MODEL_DISCLAIMER} · origin {origin["source"]}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_quality_chip(chip: Dict[str, str]) -> None:
    st.markdown(
        f"""
        <div data-testid="bp-quality" data-level="{chip["level"]}"
             style="display:inline-block;padding:0.35rem 0.8rem;border-radius:999px;
                    background:{chip["colour"]};color:#fff;font-weight:600;">
          {chip["label"]}
        </div>
        <div style="font-size:0.8rem;opacity:0.8;margin-top:0.25rem;">{chip["detail"]}</div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def _start_mqtt_client(broker_host: str, broker_port: int, topic: str, drop_threshold: float = 0.70):
    """Starts the cached MQTT subscriber background loop."""
    import socket
    import paho.mqtt.client as mqtt

    shared = _get_shared_state()
    target_host = broker_host
    try:
        socket.gethostbyname(target_host)
    except socket.gaierror:
        target_host = "localhost"

    def on_connect(client, userdata, flags, rc, properties=None):
        if getattr(rc, "value", rc) == 0:
            client.subscribe(topic)
            shared.is_connected = True
            logger.info(f"Connected to MQTT broker at {target_host}:{broker_port}, subscribed to '{topic}'")

    def on_disconnect(client, userdata, *args, **kwargs):
        shared.is_connected = False
        logger.warning("Disconnected from MQTT broker.")

    def on_message(client, userdata, msg):
        try:
            payload = msg.payload.decode("utf-8")
            parsed = parse_fhir_observation(payload, drop_threshold=drop_threshold)
            if parsed:
                shared.message_queue.put(parsed)
        except Exception as e:
            logger.error(f"Error processing MQTT message: {e}")

    try:
        try:
            client = mqtt.Client(
                callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
                client_id="brainpause-dashboard",
            )
        except (AttributeError, ValueError):
            client = mqtt.Client(client_id="brainpause-dashboard")

        client.on_connect = on_connect
        client.on_disconnect = on_disconnect
        client.on_message = on_message
        shared.client = client
        client.connect_async(target_host, broker_port, 60)
        client.loop_start()
    except Exception as e:
        logger.warning(f"Could not initialize MQTT subscriber ({target_host}:{broker_port}): {e}")


# The model is not validated: the dashboard reports what the model flagged,
# not a state of the person.
DISPLAY_LABELS = {"Lower vigilance": "Model flag: higher P(drop)", "Steady": "No model flag"}


def main():
    """Main dashboard entry point."""
    st.set_page_config(
        page_title="BrainPause — session view",
        page_icon="⏸",
        layout="wide",
        initial_sidebar_state="collapsed",
    )

    config = load_config(str(_CONFIG_PATH))
    raw_config = _load_raw_config()
    shared = _get_shared_state()
    drop_threshold = float(config.decision.probability_threshold)

    # Sidebar: connectivity settings
    st.sidebar.title("Connection settings")
    broker_host = st.sidebar.text_input("Broker Host", config.mqtt.broker_host)
    broker_port = st.sidebar.number_input("Broker Port", value=config.mqtt.broker_port)
    topic_sub = st.sidebar.text_input("Topic Pattern", "study/+/eeg/observation")
    auto_refresh = st.sidebar.checkbox("Live Update (1s cadence)", value=True)

    _start_mqtt_client(broker_host, int(broker_port), topic_sub, drop_threshold)

    if "observations" not in st.session_state:
        st.session_state["observations"] = []
    if "pause_prompt_active" not in st.session_state:
        st.session_state["pause_prompt_active"] = False

    # Drain message queue into session state (bounded to the last hour at 1 Hz)
    while not shared.message_queue.empty():
        try:
            item = shared.message_queue.get_nowait()
            st.session_state["observations"].append(item)
            if item.get("alert_triggered"):
                st.session_state["pause_prompt_active"] = True
        except queue.Empty:
            break
    st.session_state["observations"] = st.session_state["observations"][-3600:]

    obs_list = st.session_state["observations"]
    latest = obs_list[-1] if obs_list else None
    signal_usable = latest.get("is_usable", True) if latest else True

    # Fixed origin band + model disclaimer (always rendered, even before data)
    _render_origin_band(resolve_origin(latest, raw_config))

    # Dim charts and metrics (not the band) when the last window is unusable
    # Always emit this element (empty style when usable): a conditional element
    # here shifts every later element and the 1 s rerun leaves stale copies.
    dim_css = (
        """
        <style>
        [data-testid="stMetric"], [data-testid="stPlotlyChart"] {
            filter: grayscale(85%); opacity: 0.6; transition: all 0.4s ease-in-out;
        }
        </style>
        """
        if not signal_usable
        else "<style></style>"
    )
    st.markdown(dim_css, unsafe_allow_html=True)

    # Header & status indicators
    col_title, col_conn = st.columns([3, 1])
    with col_title:
        st.title("BrainPause")
        st.caption("Study-session focus companion · edge processing · wellness prototype")
        _render_quality_chip(signal_quality_indicator(latest))

    with col_conn:
        conn_badge = "🟢 Broker connected" if shared.is_connected else "🟡 Broker not connected"
        st.subheader(conn_badge)
        # Warn only for a real signal problem, not for "no pause model for this source".
        signal_problem = bool(latest) and (
            latest.get("signal_problem") or (not signal_usable and latest.get("model_applicable") is not False)
        )
        warn_slot = st.empty()  # always present: keeps the element tree stable across reruns
        if signal_problem:
            warn_slot.warning("Signal unreliable for this window. Please adjust the headband.", icon="📡")

    st.markdown("---")

    # Calm, dismissible pause suggestion (silent). The slot is created on every
    # run so the element tree keeps the same shape whether or not the prompt is
    # shown; otherwise the auto-refresh loop leaves a stale copy of the metrics.
    prompt_slot = st.container()
    with prompt_slot:
        col_p_text, col_p_btn = st.columns([4, 1])
        text_slot, btn_slot = col_p_text.empty(), col_p_btn.empty()
        if st.session_state.get("pause_prompt_active"):
            text_slot.info("**Pause suggested.** A short break may help you come back focused.", icon="☕")
            if btn_slot.button("Got it", help="Dismiss the pause suggestion"):
                st.session_state["pause_prompt_active"] = False
                st.rerun()

    # Qualitative session metrics (no absolute probability scores)
    m1, m2, m3, m4 = st.columns(4)
    total_count = len(obs_list)
    usable_count = sum(1 for o in obs_list if o.get("is_usable"))
    usable_pct = (usable_count / max(total_count, 1)) * 100.0
    alerts_count = sum(1 for o in obs_list if o.get("alert_triggered"))
    current_state = latest["vigilance_state"] if latest else "Waiting"

    m1.metric("Windows in session", f"{total_count}")
    m2.metric("Windows used", f"{usable_pct:.0f}%")
    m3.metric("Model output", DISPLAY_LABELS.get(current_state, current_state))
    m4.metric("Pauses suggested", f"{alerts_count}")

    st.markdown("---")

    st.subheader("Session timeline")

    if obs_list:
        df = pd.DataFrame([{k: v for k, v in o.items() if k != "raw"} for o in obs_list])
        df["window_idx"] = range(1, len(df) + 1)
        levels = {"No reliable signal": 0, "Signal received (no pause model)": 0.5, "Calibrating": 0.75, "Steady": 1, "Lower vigilance": 2}
        df["level"] = df["vigilance_state"].map(levels).fillna(1)

        fig = go.Figure()
        traces = (
            (1, DISPLAY_LABELS["Steady"], dict(size=7, color="#2b8a3e")),
            (2, DISPLAY_LABELS["Lower vigilance"], dict(size=8, color="#d9480f")),
            (0, "No reliable signal", dict(size=8, color="#868e96", symbol="x", opacity=0.7)),
            (0.5, "Signal received (no pause model)", dict(size=7, color="#546e7a", symbol="circle-open")),
            (0.75, "Calibrating", dict(size=7, color="#74c0fc", symbol="diamond-open")),
        )
        for level, name, marker in traces:
            part = df[df["level"] == level]
            if not part.empty:
                fig.add_trace(
                    go.Scatter(
                        x=part["window_idx"], y=[level] * len(part), mode="markers", name=name,
                        marker=marker, hovertemplate=f"Window #%{{x}}<br>{name}<extra></extra>",
                    )
                )
        fig.update_layout(
            yaxis=dict(tickvals=[0, 0.5, 0.75, 1, 2],
                       ticktext=["No reliable signal", "No pause model", "Calibrating", DISPLAY_LABELS["Steady"], DISPLAY_LABELS["Lower vigilance"]],
                       range=[-0.5, 2.5]),
            xaxis_title="Window sequence",
            template="plotly_dark",
            height=340,
            margin=dict(l=20, r=20, t=20, b=20),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Interoperability inspector (last FHIR R4 Observation JSON)"):
            st.json(inspector_view(obs_list[-1].get("raw", {})))
    else:
        st.info("Waiting for the session stream from the edge gateway...")

    if auto_refresh:
        time.sleep(1.0)
        st.rerun()


if __name__ == "__main__":
    main()
