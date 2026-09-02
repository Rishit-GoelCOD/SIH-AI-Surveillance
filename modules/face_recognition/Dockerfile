FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt
COPY . .
RUN mkdir -p watchlist raw_footage outputs

ENV CAMERA_ID=cam_01
ENV SIMILARITY_THRESHOLD=0.65
ENV FRAME_SKIP=3
ENV COOLDOWN_SECONDS=3.0
ENV VIDEO_SOURCE=raw_footage/test_clip.mp4

ENTRYPOINT ["python3", "main.py"]
CMD ["--camera-id", "cam_01"]
