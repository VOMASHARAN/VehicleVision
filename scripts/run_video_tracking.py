#!/usr/bin/env python3

import argparse
import csv
import json
import math
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
import supervision as sv

from rfdetr import RFDETRSmall
from rfdetr.assets.coco_classes import COCO_CLASSES
from trackers import ByteTrackTracker


VEHICLE_CLASSES = {"car", "motorcycle", "bus", "truck"}

def resolve_class_name(class_id, class_names=None):
    """
    RF-DETR pretrained COCO uses sparse COCO category IDs.
    Resolve using the official category-ID dictionary, not list positions.
    """
    class_id = int(class_id)

    name = COCO_CLASSES.get(class_id)

    if name is not None:
        return str(name).lower().strip().replace("_", " ")

    # Fallback for non-COCO/custom model metadata.
    if isinstance(class_names, dict):
        name = class_names.get(class_id)
        if name is None:
            name = class_names.get(str(class_id))

    elif isinstance(class_names, (list, tuple)):
        if 0 <= class_id < len(class_names):
            name = class_names[class_id]

    if name is not None:
        return str(name).lower().strip().replace("_", " ")

    return f"class_{class_id}"


def get_direction(dx, dy):
    """Direction in image coordinates; positive Y points down."""

    distance = math.hypot(dx, dy)

    if distance < 1.5:
        return "stationary"

    directions = [
        "right", "down-right", "down", "down-left",
        "left", "up-left", "up", "up-right"
    ]

    angle = math.degrees(math.atan2(dy, dx))
    index = int(round(angle / 45.0)) % 8

    return directions[index]


def main():
    parser = argparse.ArgumentParser(
        description="VehicleVision RF-DETR + ByteTrack video engine"
    )

    parser.add_argument(
        "--source",
        default="data/videos/processed/traffic_after5sec.mp4"
    )

    parser.add_argument(
        "--seconds",
        type=float,
        default=3.0,
        help="Duration to process. Use 0 for the entire video."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--output-dir",
        default="outputs/tracking_test"
    )

    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    source = Path(args.source)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source.is_file():
        raise FileNotFoundError(source)

    print("\n===== VEHICLEVISION TRACKING ENGINE =====")

    print("Input:", source)
    print("GPU:", torch.cuda.get_device_name(0))
    print("PyTorch:", torch.__version__)
    print("CUDA:", torch.version.cuda)

    # Open video.
    cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise RuntimeError("Invalid video metadata.")

    duration = total_frames / fps

    if args.seconds < 0:
        cap.release()
        raise ValueError("--seconds cannot be negative.")

    if args.seconds == 0:
        frame_limit = total_frames
    else:
        frame_limit = min(
            total_frames,
            math.ceil(args.seconds * fps)
        )

    print(f"Resolution: {width} x {height}")
    print(f"Source FPS: {fps:.2f}")
    print(f"Source duration: {duration:.2f} seconds")
    print(f"Frames to process: {frame_limit}")

    # Load detector.
    print("\nLoading RF-DETR Small...")
    load_start = time.perf_counter()

    model = RFDETRSmall(device="cuda")

    # Optimized inference predictor. Default CUDA backend uses CUDA graphs.
    predictor = model.inference()

    torch.cuda.synchronize()
    model_load_time = time.perf_counter() - load_start

    print(f"Model and predictor ready: {model_load_time:.2f}s")
    print("Class names:", predictor.class_names)

    # Initialize tracker.
    tracker = ByteTrackTracker(
        frame_rate=fps,
        lost_track_buffer=30,
        track_activation_threshold=0.25,
        minimum_consecutive_frames=1,
        minimum_iou_threshold=0.1
    )

    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()
    trace_annotator = sv.TraceAnnotator()

    output_video = output_dir / "tracked_video.mp4"
    output_csv = output_dir / "tracking_results.csv"
    output_json = output_dir / "tracking_summary.json"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_video),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not initialize MP4 video writer.")

    csv_columns = [
        "frame_index",
        "timestamp_s",
        "track_id",
        "class_id",
        "class_name",
        "confidence",
        "x1", "y1", "x2", "y2",
        "center_x", "center_y",
        "dx_px", "dy_px",
        "displacement_px",
        "image_speed_px_s",
        "image_direction"
    ]

    unique_ids = set()
    track_class_by_id = {}
    previous_positions = {}

    total_detections = 0
    frames_processed = 0

    start_time = time.perf_counter()

    try:
        with output_csv.open("w", newline="") as file:
            csv_writer = csv.DictWriter(
                file,
                fieldnames=csv_columns
            )
            csv_writer.writeheader()

            while frames_processed < frame_limit:
                success, frame = cap.read()

                if not success:
                    break

                timestamp = frames_processed / fps

                # OpenCV supplies BGR; RF-DETR expects RGB.
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                rgb_frame = np.ascontiguousarray(rgb_frame)

                # Run optimized detector.
                predictions = predictor.predict(
                    rgb_frame,
                    threshold=args.threshold
                )

                # Keep supported road-vehicle categories only.
                if len(predictions) > 0:
                    if predictions.class_id is None:
                        raise RuntimeError(
                            "RF-DETR returned detections without class IDs."
                        )

                    labels_for_predictions = [
                        resolve_class_name(
                            int(class_id),
                            predictor.class_names
                        )
                        for class_id in predictions.class_id
                    ]

                    vehicle_mask = np.array([
                        name in VEHICLE_CLASSES
                        for name in labels_for_predictions
                    ], dtype=bool)

                    vehicle_detections = predictions[vehicle_mask]

                else:
                    vehicle_detections = predictions

                total_detections += len(vehicle_detections)

                # Update persistent object tracks.
                tracked = tracker.update(
                    vehicle_detections,
                    timestamp=timestamp
                )

                # Remove detections without an assigned tracker ID.
                if len(tracked) > 0 and tracked.tracker_id is not None:
                    valid_mask = tracked.tracker_id >= 0
                    tracked = tracked[valid_mask]

                labels = []

                if len(tracked) > 0:
                    for i in range(len(tracked)):
                        track_id = int(tracked.tracker_id[i])
                        class_id = int(tracked.class_id[i])

                        class_name = resolve_class_name(
                            class_id,
                            predictor.class_names
                        )

                        confidence = (
                            float(tracked.confidence[i])
                            if tracked.confidence is not None
                            else 0.0
                        )

                        x1, y1, x2, y2 = map(
                            float,
                            tracked.xyxy[i]
                        )

                        cx = (x1 + x2) / 2.0
                        cy = (y1 + y2) / 2.0

                        unique_ids.add(track_id)
                        track_class_by_id[track_id] = class_name

                        dx = 0.0
                        dy = 0.0
                        displacement = 0.0
                        image_speed = 0.0
                        direction = "initial"

                        if track_id in previous_positions:
                            px, py, pt = previous_positions[track_id]

                            dx = cx - px
                            dy = cy - py

                            displacement = math.hypot(dx, dy)

                            elapsed = timestamp - pt

                            if elapsed > 0:
                                image_speed = displacement / elapsed

                            direction = get_direction(dx, dy)

                        previous_positions[track_id] = (
                            cx, cy, timestamp
                        )

                        labels.append(
                            f"ID {track_id} | {class_name} | {confidence:.2f}"
                        )

                        csv_writer.writerow({
                            "frame_index": frames_processed,
                            "timestamp_s": round(timestamp, 4),
                            "track_id": track_id,
                            "class_id": class_id,
                            "class_name": class_name,
                            "confidence": round(confidence, 4),
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                            "center_x": round(cx, 2),
                            "center_y": round(cy, 2),
                            "dx_px": round(dx, 2),
                            "dy_px": round(dy, 2),
                            "displacement_px": round(displacement, 2),
                            "image_speed_px_s": round(image_speed, 2),
                            "image_direction": direction
                        })

                # Draw trajectories behind bounding boxes.
                annotated = frame.copy()

                annotated = trace_annotator.annotate(
                    scene=annotated,
                    detections=tracked
                )

                annotated = box_annotator.annotate(
                    scene=annotated,
                    detections=tracked
                )

                annotated = label_annotator.annotate(
                    scene=annotated,
                    detections=tracked,
                    labels=labels
                )

                cv2.putText(
                    annotated,
                    f"VehicleVision | Frame: {frames_processed} | "
                    f"Unique tracks: {len(unique_ids)}",
                    (25, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.9,
                    (0, 255, 0),
                    2
                )

                writer.write(annotated)

                frames_processed += 1

                if frames_processed % 15 == 0:
                    elapsed = time.perf_counter() - start_time
                    current_fps = frames_processed / max(elapsed, 1e-6)

                    print(
                        f"Progress: {frames_processed}/{frame_limit} | "
                        f"Visible tracks: {len(tracked)} | "
                        f"Unique tracks: {len(unique_ids)} | "
                        f"Pipeline FPS: {current_fps:.2f}"
                    )

    finally:
        cap.release()
        writer.release()

    elapsed = time.perf_counter() - start_time

    class_counts = dict(
        sorted(Counter(track_class_by_id.values()).items())
    )

    summary = {
        "source": str(source),
        "source_duration_seconds": round(duration, 3),
        "source_fps": fps,
        "resolution": [width, height],
        "frames_processed": frames_processed,
        "processed_duration_seconds": round(
            frames_processed / fps, 3
        ),
        "model": "RF-DETR Small",
        "tracker": "ByteTrack",
        "confidence_threshold": args.threshold,
        "total_vehicle_detections_across_frames": total_detections,
        "unique_vehicle_tracks": len(unique_ids),
        "unique_tracks_by_class": class_counts,
        "pipeline_processing_fps": round(
            frames_processed / max(elapsed, 1e-6), 3
        ),
        "processing_time_seconds": round(elapsed, 3),
        "model_load_and_predictor_setup_seconds": round(
            model_load_time, 3
        )
    }

    output_json.write_text(json.dumps(summary, indent=2))

    print("\n===== PROCESSING COMPLETE =====")
    print(json.dumps(summary, indent=2))

    print("\nOUTPUT FILES:")
    print("Video:", output_video)
    print("CSV:", output_csv)
    print("Summary:", output_json)


if __name__ == "__main__":
    main()
