# Pose Estimation + Suspicious Activity / Loitering Module

**Owner:** Lakshya
**Part of:** AI Video Watching System for Border Safety (SIH problem 187)

## What this does (in plain words)
Watches a video, finds a person's body pose using MediaPipe, and checks:
- **Dwell-time**: has the person been standing still in one spot too long?
- **Posture ratio**: is their body shape unusually low (crouching/lying)?

If either crosses the set limit, it saves a "loitering" alert as one line
of JSON in `events.json` — in the exact shared format the whole team agreed on.

## Setup (do this once)
```bash
python3 -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**Important:** the pinned `mediapipe==0.10.14` matters — newer versions
(0.10.20+) removed the simple `mp.solutions.pose` API this code uses.
If pip installs a newer one and you get `AttributeError: module 'mediapipe'
has no attribute 'solutions'`, just run:
`pip install mediapipe==0.10.14`

## How to run it
```bash
python3 main.py path/to/your_test_video.mp4
```
Use the team's shared clip `cam_02` (the loitering test clip) so your
output lines up with everyone else's `camera_id` naming.

## What you'll see
- Live print statements in the terminal whenever an alert fires.
- An `events.json` file created in the same folder — one JSON line per alert.

Example of one saved alert:
```json
{"event_type": "loitering", "camera_id": "cam_02", "bbox": [120, 80, 210, 300],
 "confidence": 0.85, "extra": {"dwell_time_sec": 6.8, "posture_ratio": 1.9,
 "suspicious_posture": false}, "timestamp": "2026-08-30T09:12:44.512"}
```

## Settings you can tune (top of `main.py`)
- `DWELL_TIME_THRESHOLD_SEC` — how many seconds "still" counts as loitering (default 8)
- `MOVEMENT_TOLERANCE_PX` — how much wiggle room before we count it as "moved away" (default 40 pixels)
- `POSTURE_RATIO_LOW_THRESHOLD` — below this height/width ratio = suspicious crouch/lie-down posture (default 1.0)

## Dangerous-object scan (guns + knives)
The code also runs a second, small AI model every few frames — a
**dedicated weapon-detection model** (not a general object detector),
trained specifically to recognize two things: `guns` and `knife`.
If it finds one overlapping the person's body box, the alert's `extra`
field will show:
```json
"carrying_dangerous_object": true,
"dangerous_object_type": "guns"
```

**Setup requirement:** the file `weapon_detector.onnx` must sit in the
same folder as `main.py` (it's included alongside this README — don't
lose it). It's a real pretrained model (MIT-licensed, from a public
open-source project trained on a firearms+knives dataset), not something
you need to train yourself.

**Be honest about accuracy in your demo:** this is a community-trained
model, not a government-grade production system — it can miss objects
at odd angles, low light, or partial occlusion, and can occasionally
false-positive. Frame it as "a working weapon-detection pipeline,
demonstrating the concept" rather than "production-ready" if asked.

## Known limitations (be upfront about these in your demo)
- Tracks **one person at a time** (simplest version, good enough for a
  hackathon demo). Multi-person tracking with separate IDs is a natural
  next-phase upgrade.
- The weapon-detection model is a third-party open-source model, not
  trained by your team — good for a working demo, but real deployment
  would need testing/retraining on border-specific footage.
