# ANPR — Automatic Number Plate Recognition

A YOLO-based license plate detector combined with Tesseract OCR, with an
IoU tracker for stabilizing plate readings across video frames. Originally
built and trained in Google Colab; this version is cleaned up so it can be
cloned and run on any machine (no Colab dependencies).

## Project layout

```
anpr/
├── README.md
├── requirements.txt
├── train.py              # train the YOLO plate detector on your dataset
├── weights/               # put your trained best.pt here
└── src/
    ├── detector.py         # PlateReader: YOLO detection + OCR
    ├── plate_format.py     # Indian plate format validation
    ├── tracker.py          # IoU tracker + process_video()
    └── main.py             # CLI entry point (image or video)
```

## Setup

1. **Clone the repo and check out this branch**
   ```bash
   git clone https://github.com/Rishit-GoelCOD/SIH-AI-Surveillance.git
   cd SIH-AI-Surveillance
   git checkout feature/anpr
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   ```

3. **Install Python dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Install Tesseract OCR** (the `pytesseract` package is just a wrapper —
   the actual OCR engine has to be installed separately)
   - Ubuntu/Debian: `sudo apt-get install tesseract-ocr`
   - macOS: `brew install tesseract`
   - Windows: install from [UB-Mannheim's Tesseract build](https://github.com/UB-Mannheim/tesseract/wiki) and make sure it's on your PATH

5. **Get the trained model weights**
   The trained `best.pt` file was saved in the original Colab session's
   local disk (`/content/anpr_training/...`) and isn't included in this
   repo. Either:
   - Copy your existing `best.pt` into `weights/best.pt`, or
   - Retrain it yourself (see below) — this will also produce a fresh `best.pt`

## Training the plate detector

If you have a YOLO-format dataset (e.g. exported from Roboflow) with a
`data.yaml`:

```bash
python train.py --data path/to/dataset/data.yaml --epochs 50 --device 0
```

Use `--device cpu` if you don't have a GPU. The best weights land at
`anpr_training/license_plate_detector/weights/best.pt` — copy that file to
`weights/best.pt` to use it with the pipeline below.

## Running the pipeline

**On a single image:**
```bash
python -m src.main --weights weights/best.pt --image path/to/car.jpg --out annotated_output.jpg
```

**On a video** (runs detection + OCR + tracking across frames):
```bash
python -m src.main --weights weights/best.pt --video path/to/clip.mp4 --out anpr_output.mp4
```

Use `--device cpu` on either command if you don't have a CUDA GPU.

## How it works

1. **Detection** — a YOLOv8 model (trained on a license-plate dataset)
   finds plate bounding boxes in each frame.
2. **OCR** — each plate crop is upscaled, denoised, sharpened, and run
   through Tesseract with several preprocessing/PSM combinations; the most
   frequent clean reading across those attempts is kept.
3. **Format check** — `plate_format.py` flags whether a reading matches
   common Indian plate formats (standard state-code plates and the Bharat
   series), which is useful for filtering out obviously bad OCR reads.
4. **Tracking (video only)** — an IoU-based tracker links plate detections
   across frames so a single physical plate gets one consolidated reading
   (the most common OCR result across its track) instead of a new,
   possibly-noisy reading every frame.

## Notes

- This originated as a Google Colab notebook (`drive.mount`, `files.upload`,
  etc.). Those Colab-only cells have been replaced with a standard CLI
  (`src/main.py`) so the project can be cloned and run anywhere.
- Large generated artifacts (trained weights, training runs, datasets,
  output videos) are excluded via `.gitignore` — don't commit those to git;
  point teammates to wherever the trained weights are hosted instead
  (e.g. a release asset, Drive link, or Git LFS) if the model needs to be shared.
