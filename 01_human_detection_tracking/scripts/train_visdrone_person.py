"""Optional fine-tuning script for aerial human detection on the VisDrone-DET dataset.

Ultralytics natively downloads and prepares VisDrone via `VisDrone.yaml` (where class 0 = pedestrian
and class 1 = people). Fine-tuning at 960px boosts small high-altitude human recall substantially.

Usage:
    python scripts/train_visdrone_person.py --model yolo11n.pt --epochs 50 --imgsz 960
"""

from __future__ import annotations

import argparse
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLO on VisDrone aerial pedestrian/people imagery.")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Base YOLO checkpoint")
    parser.add_argument("--data", type=str, default="VisDrone.yaml", help="Dataset YAML (default: VisDrone.yaml)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--imgsz", type=int, default=960, help="Aerial training resolution (960 or 1280 recommended)")
    parser.add_argument("--batch", type=int, default=8, help="Batch size")
    parser.add_argument("--device", type=str, default="0", help="CUDA device ('0') or 'cpu'")
    args = parser.parse_args()

    model = YOLO(args.model)
    # Focus training solely on VisDrone human classes: 0 (pedestrian) and 1 (people)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        classes=[0, 1],
        project="runs/detect",
        name="visdrone_person",
    )


if __name__ == "__main__":
    main()
