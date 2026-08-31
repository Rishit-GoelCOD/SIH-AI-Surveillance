# SIH AI Surveillance System

AI-based surveillance prototype for CCTV/video monitoring.

## Features

- Person detection using YOLO
- Multi-object tracking using ByteTrack
- Virtual fence intrusion detection
- Loitering detection
- Crowding detection
- Security event logging
- Evidence frame generation
- Alert management
- Streamlit surveillance dashboard

## Project Structure

```text
modules/
├── detection_tracking/
│   ├── run.py
│   ├── tracker.py
│   ├── detector.py
│   ├── fence.py
│   ├── events.py
│   ├── config.json
│   ├── config_trained.json
│   └── trackers/
│
├── behavior/
│   ├── loitering.py
│   └── crowding.py
│
├── alert_manager/
│   └── process_events.py
│
└── dashboard/
    └── app.py

models/
└── yolov8s_person_v2.pt