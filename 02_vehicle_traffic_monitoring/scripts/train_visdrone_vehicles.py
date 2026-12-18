"""Fine-tune an Ultralytics YOLO aerial vehicle detector on the VisDrone-DET dataset.

Trains specifically on VisDrone vehicle classes:
  3: car, 4: van, 5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor

Usage:
    python scripts/train_visdrone_vehicles.py --model yolo11n.pt --epochs 50 --imgsz 960
"""

from __future__ import annotations

import argparse
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on VisDrone aerial vehicle classes.")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO checkpoint")
    parser.add_argument("--data", type=str, default="VisDrone.yaml", help="Ultralytics VisDrone dataset YAML")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=960, help="Training resolution (960 or 1280 recommended for nadir traffic)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ('0') or 'cpu'")
    args = parser.parse_args()

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        classes=[3, 4, 5, 6, 7, 8, 9],
        project="runs/detect",
        name="visdrone_vehicles",
    )


if __name__ == "__main__":
    main()
