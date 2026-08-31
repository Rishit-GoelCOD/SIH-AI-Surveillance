# Real-Time Face Recognition & Surveillance System

A modular, production-ready Face Recognition system built for real-time video stream processing, face enrollment/watchlist matching, event logging, and live visual inference.

---

## 📌 Quick Start: Local Webcam Face Recognition

Follow these 4 simple steps to run the project locally, enroll a person's photo, and detect them in real-time using your computer's built-in webcam.

### Step 1: Environment Setup
Ensure you have Python 3.9+ installed, then set up your local environment:

```bash
# Navigate to the module directory
cd modules/face_recognition

# Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Create your local environment configuration
cp .env.example .env
```

### Step 2: Upload Target Face Images (Watchlist)
Place clear photos of the person(s) you want to recognize inside the `watchlist/` directory. Create a dedicated folder for each person containing their image(s):

```text
watchlist/
├── elon_musk/
│   └── photo1.jpg
└── sarah_connor/
    ├── photo1.jpg
    └── photo2.png
```

### Step 3: Enroll Faces & Generate Embeddings
Run the enrollment pipeline to extract facial embeddings from the uploaded images and index them into the database:

```bash
python enrollment.py --watchlist-dir ./watchlist
```
*(Alternatively, via main CLI: `python main.py --mode enroll --watchlist-dir ./watchlist`)*

### Step 4: Launch Live Webcam Detection
Access your computer's default webcam (device `0`) to start real-time detection and recognition:

```bash
python live_inference.py --source 0
```
*(Alternatively, via main CLI: `python main.py --mode live --source 0`)*

> **Webcam Permissions Note:**
> - **macOS:** Grant Camera permission to your terminal application in *System Settings > Privacy & Security > Camera*.
> - **Linux:** Ensure your user is in the `video` group: `sudo usermod -aG video $USER`.
> - **Multiple Cameras:** If device `0` does not open your primary camera, try `--source 1` or `--source 2`.

---

## 📌 Features

- **Automated Face Enrollment (`enrollment.py`)**: Extract facial embeddings from target watchlist images and build an indexed feature database.
- **Model Loader & Abstraction (`model_loader.py`)**: Standardized model loading pipeline supporting state-of-the-art detection and recognition backends.
- **Core Recognition Engine (`recognition.py`)**: High-accuracy face detection, alignment, embedding extraction, and cosine/Euclidean distance matching against registered targets.
- **Live Stream & Video Inference (`live_inference.py`)**: Real-time video processing from RTSP streams, webcams, or raw recorded footage (`raw_footage/`).
- **Visual Overlays & Rendering (`visualization.py`)**: Annotates bounding boxes, identity tags, confidence scores, and visual alerts onto video frames.
- **Audit & Event Logging (`event_logger.py`)**: Structured logging of detection events, timestamps, alert triggers, and metadata.
- **Modular CLI Entrypoint (`main.py`)**: Unified command-line interface for enrollment, batch video processing, and live surveillance modes.
- **Docker Ready (`Dockerfile`)**: Containerized environment for reproducible deployment across edge devices, servers, and cloud instances.
- **Comprehensive Unit Testing (`tests/`)**: Automated tests validating core recognition logic, vector similarity metrics, and edge cases.

---

## 📁 Project Structure

```text
modules/face_recognition/
├── .env.example              # Template for environment configurations
├── Dockerfile                # Docker containerization configuration
├── requirements.txt          # Python dependencies
├── config.py                 # Central configuration (thresholds, paths, model settings)
├── main.py                   # Main CLI execution entry point
├── model_loader.py           # Model initialization & weight loader
├── enrollment.py             # Watchlist registration & embedding generator
├── recognition.py            # Face detection, embedding & matching logic
├── live_inference.py         # Real-time video stream processor
├── visualization.py          # Bounding box & UI visualizer
├── event_logger.py           # Event and alert logger (CSV/JSON/DB)
├── watchlist/                # Directory containing enrolled person images
├── raw_footage/              # Input video files for offline batch processing
├── outputs/                  # Rendered output videos, detection logs, snapshots
└── tests/                    # Unit and integration test suite
    ├── __init__.py
    └── test_core_logic.py
```

---

## 🛠️ Other Execution Modes

### Batch Video File Processing
Process pre-recorded video files from `raw_footage/` and save annotated output videos with match logs:
```bash
python main.py --mode video --input raw_footage/sample_feed.mp4 --output outputs/processed_sample.mp4
```

### RTSP Stream Ingestion
Stream from an IP security camera or remote network video stream:
```bash
python live_inference.py --source rtsp://username:password@ip_address:port/stream
```

### Docker Setup
Build and run the containerized application:

```bash
# Build Docker image
docker build -t face-recognition-module .

# Run container with GPU support (if available)
docker run --gpus all -it --rm \
  -v $(pwd)/watchlist:/app/watchlist \
  -v $(pwd)/raw_footage:/app/raw_footage \
  -v $(pwd)/outputs:/app/outputs \
  face-recognition-module
```

---

## ⚙️ Configuration (`config.py` & `.env`)

Key configurable parameters in `config.py` / `.env`:
- `DETECTION_CONFIDENCE_THRESHOLD`: Minimum confidence threshold for face detection.
- `RECOGNITION_SIMILARITY_THRESHOLD`: Cosine similarity cutoff for identity verification.
- `DEVICE`: Processing device (`cpu`, `cuda`, `mps`).
- `LOG_OUTPUT_DIR`: Path to store event logs and match alerts (`outputs/`).
- `SHOW_VISUALIZATION`: Boolean toggle to display UI window during inference.

---

## 🧪 Running Tests

Execute the automated test suite with `pytest`:
```bash
pytest tests/ -v
```

---

## 📝 Logging & Output

- **Match Records:** Saved automatically in `outputs/events.log` or JSON format with timestamps, matched person IDs, confidence levels, and bounding box coordinates.
- **Annotated Footage:** Exported to `outputs/` with bounding boxes, labels, and tracking IDs.

---

## 📄 License
This project is licensed under the MIT License - see the `LICENSE` file for details.
