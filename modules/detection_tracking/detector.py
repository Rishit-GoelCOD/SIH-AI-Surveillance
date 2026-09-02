from ultralytics import YOLO


class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt", device="mps"):
        self.model = YOLO(model_path)
        self.device = device

    def detect(self, frame):
        results = self.model.predict(
            source=frame,
            device=self.device,
            verbose=False
        )

        detections = []

        result = results[0]

        if result.boxes is None:
            return detections

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            confidence = float(box.conf[0])
            class_id = int(box.cls[0])

            class_name = self.model.names[class_id]

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "confidence": confidence,
                "class_id": class_id,
                "class_name": class_name
            })

        return detections