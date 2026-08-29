# AI-Based Border Surveillance & Video Analytics

> **Smart India Hackathon 2026 — SIH26187**

An AI-powered computer vision system for analyzing CCTV, video, and drone surveillance footage for border-security applications.

The project is designed as a modular pipeline where individual computer vision modules detect, analyze, and generate security-related events from surveillance footage.

---

## 🎯 Project Objective

The objective of this project is to develop an AI-based surveillance and video analytics system capable of assisting security personnel by automatically identifying potentially suspicious activities and objects in surveillance footage.

The system is designed around independent CV modules that can later be integrated into a unified surveillance pipeline.

### Core Capabilities

* 👤 Person and vehicle detection
* 🎯 Multi-object tracking
* 🚶 Human pose analysis
* ⏱️ Loitering detection
* 🚧 Fence/line crossing detection
* 🙂 Face detection and recognition
* 🚘 Automatic Number Plate Recognition (ANPR)
* 🌙 Low-light video enhancement
* 📷 Camera tampering detection
* 🚨 Unified security-event generation

---

## 🏗️ System Architecture

```text
                    CCTV / Drone / Video
                             │
                             ▼
                    ┌─────────────────┐
                    │  Video Input    │
                    └────────┬────────┘
                             │
             ┌───────────────┼────────────────┐
             │               │                │
             ▼               ▼                ▼
       Detection &      Face Recognition    ANPR
        Tracking
             │               │                │
             └───────────────┼────────────────┘
                             │
              ┌──────────────┼───────────────┐
              │              │               │
              ▼              ▼               ▼
          Behaviour      Low-Light        Tamper
           Analysis      Enhancement      Detection
              │              │               │
              └──────────────┼───────────────┘
                             ▼
                    ┌─────────────────┐
                    │  Event Engine   │
                    └────────┬────────┘
                             ▼
                       events.jsonl
                             │
                             ▼
                    Unified CV Pipeline
```

---

## 📁 Repository Structure

```text
SIH-AI-Surveillance/
│
├── data/
│   └── raw_footage/
│
├── modules/
│   ├── detection_tracking/
│   ├── face_recognition/
│   ├── anpr/
│   ├── pose_suspicious/
│   ├── lowlight_enhance/
│   └── tamper_detect/
│
├── schema/
│   └── event_schema.json
│
├── tests/
│
├── .gitignore
└── README.md
```

---

## 🧩 Modules

| Module               | Purpose                                          | Status            |
| -------------------- | ------------------------------------------------ | ----------------- |
| `detection_tracking` | Person/vehicle detection and tracking            | 🚧 In Development |
| `face_recognition`   | Face detection and recognition                   | 🚧 In Development |
| `anpr`               | Number plate detection and OCR                   | 🚧 In Development |
| `pose_suspicious`    | Pose analysis and suspicious behaviour detection | 🚧 In Development |
| `lowlight_enhance`   | Enhancement of low-light footage                 | 🚧 In Development |
| `tamper_detect`      | Detection of camera tampering                    | 🚧 In Development |

Each module is intended to be independently runnable and produce standardized security events.

---

## 📡 Event-Based Architecture

All modules will use a common event format defined in:

```text
schema/event_schema.json
```

Example:

```json
{
  "event_id": "evt_001",
  "timestamp": "2026-08-29T12:30:00",
  "video_id": "camera_01",
  "frame_id": 453,
  "module": "pose_suspicious",
  "event_type": "loitering_detected",
  "confidence": 0.91,
  "track_id": 17,
  "class_name": "person",
  "severity": "warning"
}
```

This allows outputs from different CV modules to be integrated into a single surveillance pipeline.

---

## 💻 Development Environment

Primary development platform:

* **Apple MacBook Air M4**
* Python
* PyTorch
* Apple MPS
* OpenCV
* Ultralytics YOLO

Additional modules may use:

* InsightFace / ArcFace
* EasyOCR
* ByteTrack
* ONNX Runtime

The M4 development setup uses **MPS for supported PyTorch workloads** and CPU fallback for OpenCV and other CPU-based components.

---

## 🚀 Current Development Plan

### Phase 1 — Repository & Environment

* [ ] Create GitHub repository
* [ ] Create module structure
* [ ] Create shared event schema
* [ ] Configure Python environment
* [ ] Configure PyTorch + Apple MPS
* [ ] Test YOLO inference

### Phase 2 — Individual CV Modules

* [ ] Detection + tracking
* [ ] Face recognition
* [ ] ANPR
* [ ] Pose analysis
* [ ] Loitering detection
* [ ] Fence crossing
* [ ] Low-light enhancement
* [ ] Camera tamper detection

### Phase 3 — Integration

* [ ] Standardize module outputs
* [ ] Validate `event_schema.json`
* [ ] Combine module outputs
* [ ] Build unified video-processing pipeline
* [ ] Test on complete surveillance footage

### Phase 4 — Demonstration

* [ ] Prepare test scenarios
* [ ] Generate annotated videos
* [ ] Generate security events
* [ ] Prepare SIH prototype
* [ ] Prepare presentation and video pitch

---

## 🧪 Testing

Test footage will be organized under:

```text
data/raw_footage/
```

Recommended categories:

```text
data/raw_footage/
├── day/
├── night/
├── faces/
├── plates/
├── loitering/
├── fence/
└── tamper/
```

Module-specific tests will be maintained under:

```text
tests/
```

---

## 🔀 Git Workflow

Each team member should work on a separate branch.

```bash
git checkout -b feature/<module-name>
```

Example:

```bash
git checkout -b feature/pose-detection
```

After completing a feature:

```bash
git add .
git commit -m "Add pose detection baseline"
git push origin feature/pose-detection
```

Changes should be reviewed before being merged into `main`.

---

## ⚠️ Development Principles

1. **Keep modules independent.**
2. **Use lightweight pretrained models wherever possible.**
3. **Do not train large models from scratch during the prototype phase.**
4. **Follow the shared event schema.**
5. **Keep test footage out of Git when files are too large.**
6. **Document dependencies and setup instructions for every module.**
7. **Prefer reproducible commands and configurations.**

---

## 👥 Team

**Smart India Hackathon 2026**

Project: **AI-Based Border Surveillance & Video Analytics**

Problem Statement: **SIH26187**

---

## 📌 Project Status

**🚧 Active Development**

The repository currently contains the project structure and shared architecture. Individual computer vision modules are being developed and tested independently before integration.
