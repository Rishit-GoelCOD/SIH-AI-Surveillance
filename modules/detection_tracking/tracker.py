from ultralytics import YOLO


class ObjectTracker:

    def __init__(
        self,
        model_path="yolov8n.pt",
        device="mps",
        confidence=0.35,
        classes=None
    ):

        self.model = YOLO(model_path)

        self.device = device
        self.confidence = confidence

        if classes is None:
            classes = [0]

        self.classes = classes

        # Inference resolution
        self.imgsz = 768

    def track_video(self, source):

        results = self.model.track(

            source=source,

            tracker=(
                "modules/detection_tracking/"
                "trackers/bytetrack_custom.yaml"
            ),

            device=self.device,

            persist=True,

            stream=True,

            classes=self.classes,

            conf=self.confidence,

            imgsz=self.imgsz,

            verbose=False
        )

        for result in results:

            tracked_objects = []

            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                boxes = result.boxes.xyxy.cpu().tolist()

                confidences = (
                    result.boxes.conf.cpu().tolist()
                )

                class_ids = (
                    result.boxes.cls
                    .int()
                    .cpu()
                    .tolist()
                )

                track_ids = (
                    result.boxes.id
                    .int()
                    .cpu()
                    .tolist()
                )

                for (
                    bbox,
                    confidence,
                    class_id,
                    track_id
                ) in zip(
                    boxes,
                    confidences,
                    class_ids,
                    track_ids
                ):

                    x1, y1, x2, y2 = bbox

                    tracked_objects.append({

                        "track_id": track_id,

                        "bbox": [
                            x1,
                            y1,
                            x2,
                            y2
                        ],

                        "confidence": confidence,

                        "class_id": class_id,

                        "class_name": (
                            self.model.names[class_id]
                        ),

                        "centroid": [
                            (x1 + x2) / 2,
                            (y1 + y2) / 2
                        ]
                    })

            # YOLO annotated frame
            annotated_frame = result.plot()

            yield annotated_frame, tracked_objects