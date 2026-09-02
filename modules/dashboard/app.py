import json
import os
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

ALERTS_FILE  = "output/alert_system/alerts.json"
SUMMARY_FILE = "output/alert_system/summary.json"
VIDEO_FILE   = "output/alert_system/surveillance.mp4"
EVIDENCE_DIR = "output/alert_system/evidence"

# Live orchestrator outputs
LIVE_EVENTS_FILE  = "output/events.jsonl"
LIVE_SNAPSHOT_FILE = "output/latest_frame.jpg"


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="BSF AI Surveillance",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main {
        background-color: #0b0f14;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .alert-high {
        padding: 12px;
        border-radius: 8px;
        background-color: rgba(255, 0, 0, 0.12);
        border-left: 5px solid #ff3333;
        margin-bottom: 10px;
    }

    .alert-medium {
        padding: 12px;
        border-radius: 8px;
        background-color: rgba(255, 165, 0, 0.12);
        border-left: 5px solid #ff9800;
        margin-bottom: 10px;
    }

    .alert-low {
        padding: 12px;
        border-radius: 8px;
        background-color: rgba(0, 200, 100, 0.12);
        border-left: 5px solid #00c853;
        margin-bottom: 10px;
    }

    .event-card {
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 12px;
        background-color: rgba(255,255,255,0.04);
        border: 1px solid rgba(255,255,255,0.08);
    }

    .status-online {
        color: #00e676;
        font-weight: bold;
    }

    .small-text {
        color: #9aa4af;
        font-size: 0.85rem;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD JSON
# ============================================================

def load_json(path, default):

    if not os.path.exists(path):
        return default

    try:
        with open(path, "r") as file:
            return json.load(file)

    except Exception:
        return default


def load_jsonl(path, max_events=200):
    """Load the last max_events lines from a JSONL file."""
    if not os.path.exists(path):
        return []
    events = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        events.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass
    except Exception:
        pass
    return events[-max_events:]


alerts = load_json(ALERTS_FILE, [])
summary = load_json(SUMMARY_FILE, {})


# ============================================================
# CALCULATE EVENT TYPES
# ============================================================

fence_events = [
    alert
    for alert in alerts
    if alert.get("event_type") == "fence_cross"
]

crowding_events = [
    alert
    for alert in alerts
    if alert.get("event_type") == "crowding"
]

loitering_events = [
    alert
    for alert in alerts
    if alert.get("event_type") == "loitering"
]


# Some alert processors may not preserve event_type.
# Use extra fields as fallback.

if not crowding_events:

    crowding_events = [
        alert
        for alert in alerts
        if "person_count" in alert.get("extra", {})
    ]


if not loitering_events:

    loitering_events = [
        alert
        for alert in alerts
        if "duration_seconds" in alert.get("extra", {})
    ]


# ============================================================
# HEADER
# ============================================================

st.title("🚨 BSF AI Surveillance Command Center")

st.caption(
    "AI-powered person detection • tracking • intrusion detection • "
    "virtual fence • crowding detection • loitering detection"
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ System")

    st.success("🟢 SYSTEM ONLINE")

    st.write("**Camera:** cam_01")
    st.write("**Model:** YOLOv8")
    st.write("**Tracker:** ByteTrack")
    st.write("**Detection:** Person")
    st.write("**Monitoring:** Active")

    st.divider()

    st.header("📊 Navigation")

    page = st.radio(
        "Select view",
        [
            "Live Monitor",
            "Command Center",
            "All Alerts",
            "Evidence"
        ]
    )

    st.divider()

    st.caption(
        "SIH Prototype\n"
        "AI Surveillance System"
    )


# ============================================================
# LIVE MONITOR  (reads directly from the orchestrator's output)
# ============================================================

if page == "Live Monitor":

    st.title("📡 Live Monitor")
    st.caption(
        "Reads directly from the running orchestrator — "
        "auto-refreshes every 3 seconds."
    )

    # ── Auto-refresh via JS ────────────────────────────────────
    st.components.v1.html(
        '<script>setTimeout(function(){window.parent.location.reload()},3000)</script>',
        height=0,
    )

    live_events = load_jsonl(LIVE_EVENTS_FILE, max_events=200)

    # ── Top metrics ────────────────────────────────────────────
    from collections import Counter
    type_counts = Counter(e.get("event_type", "unknown") for e in live_events)

    EVENT_ICONS = {
        "fence_cross":     "🚧",
        "loitering":       "⏱",
        "crowding":        "👥",
        "face_match":      "👤",
        "anpr":            "🚗",
        "suspicious_pose": "🤸",
        "low_light":       "🌙",
        "tamper":          "🔧",
        "tamper_recovery": "✅",
    }

    st.subheader("📊 Event Counts")
    if type_counts:
        cols = st.columns(min(len(type_counts), 5))
        for i, (etype, count) in enumerate(type_counts.most_common()):
            icon = EVENT_ICONS.get(etype, "🔔")
            cols[i % len(cols)].metric(f"{icon} {etype}", count)
    else:
        st.info("No events yet — start the orchestrator with `python main.py`.")

    st.divider()

    # ── Live camera snapshot ────────────────────────────────────
    snap_col, feed_col = st.columns([1.2, 1])

    with snap_col:
        st.subheader("📷 Latest Frame")
        if os.path.exists(LIVE_SNAPSHOT_FILE):
            mod_time = os.path.getmtime(LIVE_SNAPSHOT_FILE)
            import datetime as _dt
            age_s = _dt.datetime.now().timestamp() - mod_time
            st.image(LIVE_SNAPSHOT_FILE, use_container_width=True)
            st.caption(f"Frame saved {age_s:.1f}s ago")
        else:
            st.info(
                "📷 No snapshot yet — "
                "start the orchestrator: `.\ run.bat --source 0`"
            )

    with feed_col:
        st.subheader("📋 Latest Events")
        if live_events:
            for evt in reversed(live_events[-15:]):
                etype  = evt.get("event_type", "unknown")
                icon   = EVENT_ICONS.get(etype, "🔔")
                cam    = evt.get("camera_id",  "?")
                conf   = float(evt.get("confidence", 0))
                ts     = evt.get("timestamp", "")[:19].replace("T", " ")
                extra  = evt.get("extra", {})

                # Build a one-line detail string from extra fields
                detail_parts = []
                if "track_id" in extra:
                    detail_parts.append(f"track {extra['track_id']}")
                if "direction" in extra:
                    detail_parts.append(extra["direction"])
                if "plate_number" in extra:
                    detail_parts.append(extra["plate_number"])
                if "matched_name" in extra:
                    detail_parts.append(extra["matched_name"])
                if "tamper_type" in extra:
                    detail_parts.append(extra["tamper_type"])
                if "duration_seconds" in extra:
                    detail_parts.append(f"{extra['duration_seconds']}s")
                detail = " | ".join(detail_parts) if detail_parts else ""

                css_class = (
                    "alert-high"   if etype in ("fence_cross", "tamper", "suspicious_pose")
                    else "alert-medium" if etype in ("loitering", "crowding", "face_match")
                    else "alert-low"
                )
                st.markdown(
                    f'<div class="{css_class}">&nbsp;'
                    f'<b>{icon} {etype}</b> &nbsp;'
                    f'<span class="small-text">{ts} | {cam} | conf {conf:.2f}'
                    f'{"|" + detail if detail else ""}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.info("Waiting for events…")

    st.divider()
    st.caption(
        f"Showing last 200 events from `{LIVE_EVENTS_FILE}` · "
        "Page reloads every 3 s automatically."
    )


# ============================================================
# COMMAND CENTER
# ============================================================

elif page == "Command Center":

    # --------------------------------------------------------
    # TOP METRICS
    # --------------------------------------------------------

    total_alerts = summary.get(
        "total_alerts",
        len(alerts)
    )

    high_alerts = summary.get(
        "high",
        0
    )

    medium_alerts = summary.get(
        "medium",
        0
    )

    low_alerts = summary.get(
        "low",
        0
    )

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "🚨 Total Alerts",
            total_alerts
        )

    with col2:
        st.metric(
            "🔴 High Priority",
            high_alerts
        )

    with col3:
        st.metric(
            "🟠 Medium Priority",
            medium_alerts
        )

    with col4:
        st.metric(
            "🟢 Low Priority",
            low_alerts
        )

    st.divider()


    # --------------------------------------------------------
    # DETECTION ANALYTICS
    # --------------------------------------------------------

    st.subheader("📊 AI Detection Analytics")

    d1, d2, d3, d4 = st.columns(4)

    with d1:

        st.metric(
            "🚧 Fence Crossings",
            len(fence_events)
        )

    with d2:

        st.metric(
            "👥 Crowding Events",
            len(crowding_events)
        )

    with d3:

        st.metric(
            "⏱ Loitering Events",
            len(loitering_events)
        )

    with d4:

        total_detections = (
            len(fence_events)
            + len(crowding_events)
            + len(loitering_events)
        )

        st.metric(
            "🧠 Behavioral Events",
            total_detections
        )

    st.divider()


    # --------------------------------------------------------
    # SURVEILLANCE FEED
    # --------------------------------------------------------

    video_col, status_col = st.columns(
        [2.4, 1]
    )

    with video_col:

        st.subheader("📹 Surveillance Feed")

        if os.path.exists(VIDEO_FILE):

            st.video(
                VIDEO_FILE
            )

            st.caption(
                "Processed surveillance video • "
                "YOLOv8 + ByteTrack + Virtual Fence"
            )

        else:

            st.error(
                "Surveillance video not found."
            )

            st.code(
                VIDEO_FILE
            )


    # --------------------------------------------------------
    # LIVE STATUS
    # --------------------------------------------------------

    with status_col:

        st.subheader("📡 Live Status")

        st.success(
            "● CAMERA ONLINE"
        )

        st.info(
            "📹 cam_01"
        )

        st.warning(
            "⚠ INTRUSION MONITORING ACTIVE"
        )

        st.write(
            "**Detection:** Person"
        )

        st.write(
            "**Tracking:** ByteTrack"
        )

        st.write(
            "**Fence:** Enabled"
        )

        st.write(
            "**Crowding:** Enabled"
        )

        st.write(
            "**Loitering:** Enabled"
        )

        st.write(
            f"**Total Events:** {total_alerts}"
        )


    st.divider()


    # --------------------------------------------------------
    # DIRECTION ANALYTICS
    # --------------------------------------------------------

    st.subheader(
        "↔️ Intrusion Direction"
    )

    a_to_b = sum(
        1
        for alert in alerts
        if alert.get("direction")
        == "side_a_to_side_b"
    )

    b_to_a = sum(
        1
        for alert in alerts
        if alert.get("direction")
        == "side_b_to_side_a"
    )

    direction_col1, direction_col2 = st.columns(2)

    with direction_col1:

        st.metric(
            "➡️ Side A → Side B",
            a_to_b
        )

    with direction_col2:

        st.metric(
            "⬅️ Side B → Side A",
            b_to_a
        )


    st.divider()


    # --------------------------------------------------------
    # BEHAVIORAL EVENTS
    # --------------------------------------------------------

    st.subheader(
        "🧠 Behavioral Intelligence"
    )

    behavior_col1, behavior_col2 = st.columns(2)

    with behavior_col1:

        st.markdown(
            "### 👥 Crowding Detection"
        )

        if crowding_events:

            for event in reversed(crowding_events):

                extra = event.get(
                    "extra",
                    {}
                )

                person_count = extra.get(
                    "person_count",
                    "N/A"
                )

                threshold = extra.get(
                    "threshold",
                    "N/A"
                )

                frame = extra.get(
                    "frame",
                    "N/A"
                )

                st.warning(
                    f"**Crowding detected** — "
                    f"{person_count} persons "
                    f"(threshold: {threshold}) "
                    f"at frame {frame}"
                )

        else:

            st.success(
                "No crowding events detected."
            )


    with behavior_col2:

        st.markdown(
            "### ⏱ Loitering Detection"
        )

        if loitering_events:

            for event in reversed(loitering_events):

                extra = event.get(
                    "extra",
                    {}
                )

                track_id = extra.get(
                    "track_id",
                    "N/A"
                )

                duration = extra.get(
                    "duration_seconds",
                    "N/A"
                )

                movement = extra.get(
                    "movement_pixels",
                    "N/A"
                )

                frame = extra.get(
                    "frame",
                    "N/A"
                )

                st.warning(
                    f"**Loitering detected** — "
                    f"Track {track_id} | "
                    f"Duration: {duration}s | "
                    f"Movement: {movement}px | "
                    f"Frame: {frame}"
                )

        else:

            st.success(
                "No loitering events detected."
            )


    st.divider()


    # --------------------------------------------------------
    # RECENT HIGH PRIORITY EVENTS
    # --------------------------------------------------------

    st.subheader(
        "🔴 Recent High-Priority Events"
    )

    high_events = [
        alert
        for alert in alerts
        if alert.get("alert_level") == "HIGH"
    ]

    if not high_events:

        st.success(
            "No high-priority events detected."
        )

    else:

        for alert in reversed(high_events[-10:]):

            alert_id = alert.get(
                "alert_id",
                "UNKNOWN"
            )

            confidence = float(
                alert.get(
                    "confidence",
                    0
                )
            )

            track_id = alert.get(
                "track_id",
                "N/A"
            )

            direction = alert.get(
                "direction",
                "N/A"
            )

            event_type = alert.get(
                "event_type",
                "unknown"
            )

            frame = alert.get(
                "frame",
                "N/A"
            )

            st.markdown(
                f"""
                <div class="alert-high">
                    <b>🔴 {alert_id}</b>
                    &nbsp;&nbsp;
                    <b>Event:</b> {event_type}
                    &nbsp;&nbsp;
                    <b>Track:</b> {track_id}
                    &nbsp;&nbsp;
                    <b>Confidence:</b> {confidence:.2f}
                    <br>
                    <span class="small-text">
                    Direction: {direction} |
                    Frame: {frame}
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# ALL ALERTS
# ============================================================

elif page == "All Alerts":

    st.header(
        "🔍 Security Alerts"
    )

    st.caption(
        f"Total events detected: {len(alerts)}"
    )

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    filter_col1, filter_col2, filter_col3 = st.columns(3)

    with filter_col1:

        level_filter = st.selectbox(
            "Alert Level",
            [
                "ALL",
                "HIGH",
                "MEDIUM",
                "LOW"
            ]
        )

    with filter_col2:

        event_filter = st.selectbox(
            "Event Type",
            [
                "ALL",
                "fence_cross",
                "crowding",
                "loitering"
            ]
        )

    with filter_col3:

        direction_filter = st.selectbox(
            "Direction",
            [
                "ALL",
                "side_a_to_side_b",
                "side_b_to_side_a"
            ]
        )


    filtered_alerts = alerts


    if level_filter != "ALL":

        filtered_alerts = [
            alert
            for alert in filtered_alerts
            if alert.get("alert_level")
            == level_filter
        ]


    if event_filter != "ALL":

        filtered_alerts = [
            alert
            for alert in filtered_alerts
            if alert.get("event_type")
            == event_filter
        ]


    if direction_filter != "ALL":

        filtered_alerts = [
            alert
            for alert in filtered_alerts
            if alert.get("direction")
            == direction_filter
        ]


    st.write(
        f"Showing **{len(filtered_alerts)}** events"
    )


    # --------------------------------------------------------
    # ALERT LIST
    # --------------------------------------------------------

    for alert in reversed(filtered_alerts):

        level = alert.get(
            "alert_level",
            "UNKNOWN"
        )

        if level == "HIGH":
            icon = "🔴"

        elif level == "MEDIUM":
            icon = "🟠"

        else:
            icon = "🟢"


        alert_id = alert.get(
            "alert_id",
            "UNKNOWN"
        )

        confidence = float(
            alert.get(
                "confidence",
                0
            )
        )

        track_id = alert.get(
            "track_id",
            "N/A"
        )

        direction = alert.get(
            "direction",
            "N/A"
        )

        camera_id = alert.get(
            "camera_id",
            "unknown"
        )

        frame = alert.get(
            "frame",
            "N/A"
        )

        timestamp = alert.get(
            "timestamp",
            "N/A"
        )

        event_type = alert.get(
            "event_type",
            "unknown"
        )

        evidence = alert.get(
            "evidence"
        )


        with st.container(
            border=True
        ):

            top1, top2, top3 = st.columns(
                [2, 2, 1]
            )

            with top1:

                st.markdown(
                    f"### {icon} {level} — {alert_id}"
                )

            with top2:

                st.write(
                    f"**Event:** {event_type}"
                )

            with top3:

                st.write(
                    f"**Confidence:** {confidence:.2f}"
                )


            d1, d2, d3, d4 = st.columns(4)

            with d1:

                st.write(
                    f"**Track ID**\n\n{track_id}"
                )

            with d2:

                st.write(
                    f"**Direction**\n\n{direction}"
                )

            with d3:

                st.write(
                    f"**Frame**\n\n{frame}"
                )

            with d4:

                st.write(
                    f"**Camera**\n\n{camera_id}"
                )


            st.caption(
                f"Timestamp: {timestamp}"
            )


            if evidence and os.path.exists(
                evidence
            ):

                with st.expander(
                    "📸 View Evidence"
                ):

                    st.image(
                        evidence,
                        caption=(
                            f"{alert_id} • "
                            f"Frame {frame}"
                        ),
                        width=600
                    )


# ============================================================
# EVIDENCE PAGE
# ============================================================

elif page == "Evidence":

    st.header(
        "📸 Evidence Center"
    )

    st.caption(
        "Captured evidence associated with detected security events."
    )

    if not alerts:

        st.info(
            "No events available."
        )

    else:

        evidence_found = False

        for alert in reversed(alerts):

            evidence = alert.get(
                "evidence"
            )

            if not evidence:
                continue

            if not os.path.exists(
                evidence
            ):
                continue

            evidence_found = True

            alert_id = alert.get(
                "alert_id",
                "UNKNOWN"
            )

            level = alert.get(
                "alert_level",
                "UNKNOWN"
            )

            event_type = alert.get(
                "event_type",
                "unknown"
            )

            frame = alert.get(
                "frame",
                "N/A"
            )

            confidence = float(
                alert.get(
                    "confidence",
                    0
                )
            )

            direction = alert.get(
                "direction",
                "unknown"
            )


            with st.container(
                border=True
            ):

                st.markdown(
                    f"### {alert_id} — {level}"
                )

                st.write(
                    f"**Event:** {event_type}"
                )

                info1, info2, info3 = st.columns(3)

                with info1:

                    st.write(
                        f"**Frame:** {frame}"
                    )

                with info2:

                    st.write(
                        f"**Confidence:** {confidence:.2f}"
                    )

                with info3:

                    st.write(
                        f"**Direction:** {direction}"
                    )

                st.image(
                    evidence,
                    caption=f"Evidence — {alert_id}",
                    width=700
                )


        if not evidence_found:

            st.info(
                "No evidence images found."
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "BSF AI Surveillance System • "
    "YOLOv8 • ByteTrack • Virtual Fence • "
    "Crowding • Loitering • Security Event Manager"
)