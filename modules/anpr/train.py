"""
Train the YOLO license-plate detector on your own dataset.

Expects a YOLO-format dataset with a data.yaml file (e.g. exported from
Roboflow), such as:

    dataset/
        data.yaml
        train/images, train/labels
        valid/images, valid/labels
        test/images,  test/labels

Usage:
    python train.py --data path/to/dataset/data.yaml --epochs 50
"""

import argparse

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(description="Train YOLO license-plate detector")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--base-model", default="yolov8n.pt", help="Pretrained YOLO checkpoint to start from")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default=0, help="0 for first GPU, or 'cpu'")
    parser.add_argument("--project", default="anpr_training", help="Output directory for training run")
    parser.add_argument("--name", default="license_plate_detector", help="Run name")
    args = parser.parse_args()

    device = "cpu" if str(args.device).lower() == "cpu" else int(args.device)

    model = YOLO(args.base_model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=args.project,
        name=args.name,
    )

    print(f"\nTraining complete. Best weights: {args.project}/{args.name}/weights/best.pt")


if __name__ == "__main__":
    main()
