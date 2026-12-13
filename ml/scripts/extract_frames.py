
import cv2
import argparse
from pathlib import Path


def extract_frames(video_path, output_dir, interval):
    video_path = Path(video_path)
    output_dir = Path(output_dir)

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        raise RuntimeError("Could not determine video FPS.")

    frame_interval = max(1, round(fps * interval))

    frame_number = 0
    saved_count = 0

    while True:
        success, frame = cap.read()

        if not success:
            break

        if frame_number % frame_interval == 0:
            filename = output_dir / f"frame_{saved_count:06d}.jpg"

            if cv2.imwrite(str(filename), frame):
                saved_count += 1

        frame_number += 1

    cap.release()

    print("\nExtraction completed.")
    print(f"Video: {video_path}")
    print(f"FPS: {fps:.2f}")
    print(f"Frames processed: {frame_number}")
    print(f"Frames saved: {saved_count}")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract frames from solar-panel videos."
    )

    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=1.0)

    args = parser.parse_args()

    extract_frames(
        args.video,
        args.output,
        args.interval
    )
