from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a one-image RF-DETR Small smoke test and save an annotation."
    )
    parser.add_argument("--image", required=True, type=Path, help="Path to a real test image")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--output", type=Path, default=Path("outputs/rfdetr_smoke_test.jpg"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.image.is_file():
        print(f"ERROR: image does not exist: {args.image}", file=sys.stderr)
        return 2
    if not 0.0 < args.threshold < 1.0:
        print("ERROR: --threshold must be between 0 and 1", file=sys.stderr)
        return 2

    image_bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image_bgr is None:
        print(f"ERROR: OpenCV could not read: {args.image}", file=sys.stderr)
        return 2

    try:
        import torch
        import supervision as sv
        from rfdetr import RFDETRSmall
    except Exception as exc:
        print(
            "ERROR: model dependencies could not be imported. "
            "Activate the VehicleVision .venv and install rfdetr + opencv-python-headless.\n"
            f"Details: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 3

    print(f"Input: {args.image} ({image_bgr.shape[1]}x{image_bgr.shape[0]})")
    print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("WARNING: CUDA is unavailable; RF-DETR may run on CPU and be slow.")

    # RF-DETR's predict API accepts RGB NumPy arrays and returns sv.Detections.
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    print("Loading RF-DETR Small (the first run downloads pretrained weights)...")
    start = time.perf_counter()
    model = RFDETRSmall()
    load_seconds = time.perf_counter() - start

    start = time.perf_counter()
    detections = model.predict(image_rgb, threshold=args.threshold)
    inference_seconds = time.perf_counter() - start

    annotated = image_bgr.copy()
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    annotated = box_annotator.annotate(scene=annotated, detections=detections)

    class_names = detections.data.get("class_name")
    labels: list[str] = []
    for index in range(len(detections)):
        class_name = str(class_names[index]) if class_names is not None else f"class_{int(detections.class_id[index])}"
        confidence = float(detections.confidence[index]) if detections.confidence is not None else 0.0
        labels.append(f"{class_name} {confidence:.2f}")
    annotated = label_annotator.annotate(scene=annotated, detections=detections, labels=labels)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), annotated):
        print(f"ERROR: failed to write output: {args.output}", file=sys.stderr)
        return 4

    print("\n=== Smoke test results ===")
    print(f"Detections: {len(detections)}")
    print(f"Model load time: {load_seconds:.2f} s")
    print(f"Inference time: {inference_seconds:.3f} s")
    print(f"Annotated image: {args.output.resolve()}")
    if class_names is not None:
        for name in sorted({str(item) for item in class_names}):
            print(f"  - {name}: {sum(str(item) == name for item in class_names)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
