# SIH AI Surveillance — Integrated Pipeline

> **6 independently-built CV modules unified into one real-time inference pipeline.**  
> No model training — inference only on pretrained weights.

---

## Architecture

```
main.py (Orchestrator)
├── modules/integration/
│   ├── lowlight_adapter.py   ← CLAHE pre-processor (every frame, inline)
│   ├── tamper_adapter.py     ← Blackout/freeze detector (every frame, inline)
│   ├── detection_adapter.py  ← YOLOv8 + ByteTrack + VirtualFence (threaded)
│   ├── face_adapter.py       ← InsightFace + ArcFace recognition (threaded)
│   ├── anpr_adapter.py       ← YOLOv8 plates + Tesseract OCR (threaded)
│   ├── pose_adapter.py       ← MediaPipe Pose + weapon ONNX (threaded)
│   └── event_writer.py       ← Thread-safe JSONL writer
│
├── output/
│   ├── events.jsonl          ← Unified event stream (all modules)
│   └── latest_frame.jpg      ← Live dashboard snapshot
│
└── modules/dashboard/app.py  ← Streamlit dashboard (Live Monitor + history)
```

### Shared Event Schema
Every module emits exactly:
```json
{
  "event_type": "face_match",
  "timestamp":  "2024-01-15T10:30:00.123456+00:00",
  "camera_id":  "cam_01",
  "bbox":       [x1, y1, x2, y2],
  "confidence": 0.92,
  "extra":      { "matched_name": "Alice", "is_authorized": true }
}
```

---

## Quick Start (local)

```bash
# 1. Install dependencies
pip install -r requirements.txt
# Also install Tesseract: https://github.com/UB-Mannheim/tesseract/wiki (Windows)

# 2. (Optional) Add faces to recognise
#    Put photos in modules/face_recognition/watchlist/<PersonName>.jpg

# 3. (Optional) Add ANPR weights
#    Copy best.pt to modules/anpr/weights/best.pt

# 4. Run on webcam
python main.py --source 0

# 5. Run on a video file
python main.py --source path/to/video.mp4

# 6. Run headless (no display window)
python main.py --source 0 --headless

# 7. Open the dashboard (separate terminal)
streamlit run modules/dashboard/app.py
```

Navigate to the **Live Monitor** tab in the dashboard for real-time events and the camera snapshot.

---

## Docker

```bash
# Start all three services (orchestrator + dashboard + auto-backup)
docker compose up --build

# Use a video file instead of webcam
VIDEO_SOURCE=path/to/video.mp4 docker compose up

# Dashboard → http://localhost:8501
```

---

## Configuration

Edit `config.yaml` to tune every parameter without touching source code:

| Key | Default | Effect |
|---|---|---|
| `source` | `0` | Webcam index / file path / RTSP URL |
| `camera_id` | `cam_01` | Camera ID stamped on all events |
| `device` | `cpu` | `cpu`, `cuda`, or `mps` |
| `intervals.detection` | `1` | Run detection every N frames |
| `intervals.face` | `5` | Run face recognition every N frames |
| `intervals.anpr` | `10` | Run plate OCR every N frames |
| `intervals.pose` | `3` | Run pose detection every N frames |
| `detection.fence.point1/2` | `[200,570]` / `[1800,570]` | Virtual fence line endpoints |

---

## Module Status After Integration

| Module | Event Type | Status |
|---|---|---|
| `detection_tracking` | `fence_cross`, `loitering`, `crowding` | ✅ Compliant |
| `face_recognition` | `face_match` | ✅ Fixed (JSONL flush) |
| `lowlight_enhance` | `low_light` | ✅ Fixed (`data`→`extra`, added `bbox`) |
| `tamper_detect` | `tamper`, `tamper_recovery` | ✅ Fixed (broken import, CLI) |
| `anpr` | `anpr` | ✅ Fixed (event emission added) |
| `pose_suspicious` | `suspicious_pose` | ✅ Compliant |
| `behavior` | (library, used by detection) | ✅ No changes needed |
| `alert_manager` | (consumer) | ✅ No changes needed |
| `dashboard` | (consumer + Live Monitor) | ✅ Extended |

---

## Backup

Events and face enrollment data are backed up automatically every 10 minutes in Docker.  
Run manually at any time:

```bash
python backup.py
# Creates: backups/backup_YYYYMMDD_HHMMSS/
```

---

## Enrol a Face

```bash
# Add an image to the watchlist directory
cp photo_of_alice.jpg modules/face_recognition/watchlist/Alice.jpg

# Delete cached embeddings so new person is picked up on next start
del modules\face_recognition\outputs\watchlist_embeddings.npz
```

The pipeline will log `face_match` events with `matched_name: "Alice"` automatically.
