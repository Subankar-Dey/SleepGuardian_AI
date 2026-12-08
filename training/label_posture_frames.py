"""Manually label posture frames from a video for SleepGuardian-AI.

This tool is deliberately independent of modules.trained_posture: it labels
frames for a human annotator and does not require a trained model to run.

Keys while a frame is displayed:
  1 = Supine
  2 = Left Side
  3 = Right Side
  U = Uncertain (excluded from supervised training)
  N or SPACE = leave unlabeled and move on
  B = undo the previous annotation and revisit that frame
  Q or ESC = save and quit

Run from the SleepGuardian-AI project root:
  python -m training.label_posture_frames "data/sample_videos/rgb.avi"
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import cv2
except ImportError as exc:  # pragma: no cover - depends on user environment
    raise SystemExit(
        "OpenCV is required. Activate the project virtual environment and install "
        "the project's requirements first."
    ) from exc

LABELS = {
    "1": ("Supine", 0),
    "2": ("Left Side", 1),
    "3": ("Right Side", 2),
    "u": ("Uncertain", ""),
}
FIELDS = [
    "image_path",
    "source_video",
    "frame_index",
    "timestamp_sec",
    "label",
    "label_id",
    "annotated_at_utc",
]


def relative_or_absolute(path: Path, root: Path) -> str:
    """Prefer portable project-relative paths, falling back to absolute paths."""
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        return []
    try:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or not {"source_video", "frame_index", "label"}.issubset(reader.fieldnames):
                raise ValueError(
                    f"{csv_path} exists but does not look like this tool's manifest. "
                    "Choose another --output-csv file or back up the existing CSV."
                )
            rows = []
            for item in reader:
                rows.append({field: str(item.get(field, "") or "") for field in FIELDS})
            return rows
    except (OSError, csv.Error) as exc:
        raise SystemExit(f"Could not read annotation CSV '{csv_path}': {exc}") from exc


def save_rows(csv_path: Path, rows: list[dict[str, str]]) -> None:
    """Write the full manifest atomically so annotations survive interruptions."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    try:
        with temp_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp_path, csv_path)
    except OSError as exc:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise SystemExit(f"Could not save annotations to '{csv_path}': {exc}") from exc


def safe_stem(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_")
    return cleaned or "video"


def add_text_panel(frame, lines: list[str]):
    """Add readable instructions to a copy of the video frame."""
    display = frame.copy()
    panel_h = 34 + 25 * len(lines)
    overlay = display.copy()
    cv2.rectangle(overlay, (0, 0), (display.shape[1], min(panel_h, display.shape[0])), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.72, display, 0.28, 0, display)
    y = 25
    for line in lines:
        cv2.putText(
            display, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58,
            (255, 255, 255), 1, cv2.LINE_AA
        )
        y += 25
    return display


def build_manifest_for_video(
    video_path: Path,
    output_dir: Path,
    interval_sec: float,
    max_frames: int | None,
    rows: list[dict[str, str]],
    root: Path,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if fps <= 0 or total_frames <= 0:
        cap.release()
        raise SystemExit("Could not determine video FPS/frame count; the video may be unsupported or damaged.")

    step = max(1, int(round(interval_sec * fps)))
    frame_indices = list(range(0, total_frames, step))
    if max_frames is not None:
        frame_indices = frame_indices[:max_frames]

    frames_dir = output_dir / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    video_id = str(video_path.resolve())
    path_prefix = safe_stem(video_path.stem)

    # Keep existing manifest rows and annotations; only add missing candidate frames.
    existing_keys = {(r.get("source_video", ""), r.get("frame_index", "")) for r in rows}
    video_rows: list[dict[str, str]] = []
    for frame_index in frame_indices:
        timestamp = frame_index / fps
        image_path = frames_dir / f"{path_prefix}_f{frame_index:08d}.jpg"
        if not image_path.exists():
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = cap.read()
            if not ok or frame is None:
                print(f"Warning: couldn't read frame {frame_index}; skipping it.", file=sys.stderr)
                continue
            if not cv2.imwrite(str(image_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                cap.release()
                raise SystemExit(f"Failed to write frame image: {image_path}")

        key = (video_id, str(frame_index))
        if key not in existing_keys:
            row = {
                "image_path": relative_or_absolute(image_path, root),
                "source_video": video_id,
                "frame_index": str(frame_index),
                "timestamp_sec": f"{timestamp:.3f}",
                "label": "",
                "label_id": "",
                "annotated_at_utc": "",
            }
            rows.append(row)
            existing_keys.add(key)
            video_rows.append(row)
        else:
            # Reuse the original row to preserve an existing label and its metadata.
            matched = next(
                (r for r in rows if r.get("source_video", "") == video_id and r.get("frame_index", "") == str(frame_index)),
                None,
            )
            if matched is not None:
                # Repair a missing image path if the image was moved/deleted.
                if not matched.get("image_path") or not Path(matched["image_path"]).exists():
                    matched["image_path"] = relative_or_absolute(image_path, root)
                video_rows.append(matched)

    cap.release()
    # The CSV order follows the sampled video frames, not filesystem order.
    video_rows.sort(key=lambda row: int(row.get("frame_index") or 0))
    return rows, video_rows


def show_frame(frame, row: dict[str, str], position: int, total: int, window_title: str) -> int:
    lines = [
        f"Frame {position + 1}/{total} | t={float(row.get('timestamp_sec') or 0):.2f}s | {Path(row.get('source_video') or '').name}",
        "1 Supine   2 Left Side   3 Right Side   U Uncertain (exclude)",
        "N/SPACE skip   B undo previous label   Q/ESC save and quit",
    ]
    if row.get("label"):
        lines.insert(1, f"Current saved label: {row['label']}")
    cv2.imshow(window_title, add_text_panel(frame, lines))
    return cv2.waitKey(0) & 0xFF


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sample a video and manually label posture frames for SleepGuardian-AI."
    )
    parser.add_argument("video", help="Path to a video file, e.g. data/sample_videos/rgb.avi")
    parser.add_argument(
        "--interval", type=float, default=1.0,
        help="Seconds between sampled frames (default: 1.0). Use 2.0 to label less frequently.",
    )
    parser.add_argument(
        "--output-dir", default="data/manual_posture_labels",
        help="Folder for extracted frame images (default: data/manual_posture_labels).",
    )
    parser.add_argument(
        "--output-csv", default=None,
        help="Annotation CSV path (default: <output-dir>/labels.csv).",
    )
    parser.add_argument(
        "--max-frames", type=int, default=None,
        help="Optional cap on sampled frames for a quick test run.",
    )
    parser.add_argument(
        "--review-existing", action="store_true",
        help="Show already-labeled frames again so their labels can be corrected.",
    )
    args = parser.parse_args()

    if args.interval <= 0:
        parser.error("--interval must be greater than zero")
    if args.max_frames is not None and args.max_frames < 1:
        parser.error("--max-frames must be at least 1")

    video_path = Path(args.video).expanduser()
    if not video_path.is_file():
        raise SystemExit(f"Video file not found: {video_path}\nRun this command from the SleepGuardian-AI project root or pass the full path.")
    video_path = video_path.resolve()
    root = Path.cwd().resolve()
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = root / output_dir
    output_dir = output_dir.resolve()
    csv_path = Path(args.output_csv).expanduser() if args.output_csv else output_dir / "labels.csv"
    if not csv_path.is_absolute():
        csv_path = root / csv_path
    csv_path = csv_path.resolve()

    rows = load_rows(csv_path)
    rows, video_rows = build_manifest_for_video(
        video_path, output_dir, args.interval, args.max_frames, rows, root
    )
    save_rows(csv_path, rows)

    if not video_rows:
        print("No readable frames were found to label.")
        return 1

    eligible = [
        row for row in video_rows
        if args.review_existing or not row.get("label")
    ]
    if not eligible:
        counts = {name: sum(1 for row in video_rows if row.get("label") == name) for name, _ in LABELS.values()}
        print("All sampled frames for this video already have labels.")
        print(f"To review/correct them, run again with --review-existing. CSV: {csv_path}")
        return 0

    print(f"Video: {video_path}")
    print(f"Sampled frames: {len(video_rows)}; to annotate this run: {len(eligible)}")
    print(f"Frame images: {output_dir / 'frames'}")
    print(f"Annotations CSV: {csv_path}")
    print("Tip: if the video is long, stop with Q and resume later; labels are saved after every keypress.")

    row_lookup = {(row.get("source_video", ""), row.get("frame_index", "")): row for row in rows}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Could not reopen video: {video_path}")

    window_title = "SleepGuardian-AI - Manual Posture Labeling"
    history: list[dict[str, str]] = []
    i = 0
    try:
        while i < len(eligible):
            row = eligible[i]
            img_path = Path(row["image_path"])
            if not img_path.is_absolute():
                img_path = root / img_path
            frame = cv2.imread(str(img_path))
            if frame is None:
                # If an image was deleted, regenerate it from the original video.
                frame_index = int(row["frame_index"])
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if not ok or frame is None:
                    print(f"Warning: couldn't read {img_path}; skipping this frame.", file=sys.stderr)
                    i += 1
                    continue
                img_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(img_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

            key = show_frame(frame, row, i, len(eligible), window_title)
            if key in (ord("q"), ord("Q"), 27):
                break
            if key in (ord("1"), ord("2"), ord("3"), ord("u"), ord("U")):
                label, label_id = LABELS[chr(key).lower()]
                row["label"] = label
                row["label_id"] = "" if label_id == "" else str(label_id)
                row["annotated_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                history.append(row)
                save_rows(csv_path, rows)
                i += 1
            elif key in (ord("n"), ord("N"), 32):
                # Blank labels are intentionally excluded from supervised training.
                row["label"] = ""
                row["label_id"] = ""
                row["annotated_at_utc"] = ""
                save_rows(csv_path, rows)
                i += 1
            elif key in (ord("b"), ord("B")):
                if history:
                    previous = history.pop()
                    previous["label"] = ""
                    previous["label_id"] = ""
                    previous["annotated_at_utc"] = ""
                    # Revisit the most recently annotated row on the next loop.
                    try:
                        i = eligible.index(previous)
                    except ValueError:
                        i = max(0, i - 1)
                    save_rows(csv_path, rows)
                else:
                    print("Nothing to undo yet.")
            else:
                # Ignore unknown keys and keep the same frame on screen.
                continue
    finally:
        cap.release()
        cv2.destroyAllWindows()
        save_rows(csv_path, rows)

    labeled = sum(1 for row in video_rows if row.get("label") in {"Supine", "Left Side", "Right Side"})
    uncertain = sum(1 for row in video_rows if row.get("label") == "Uncertain")
    print("\nAnnotations saved.")
    print(f"Confirmed posture labels for this video: {labeled}")
    print(f"Uncertain/excluded: {uncertain}")
    print(f"CSV: {csv_path}")
    print("Note: these labels do not retrain or modify the model. The training script must explicitly load this CSV before they affect training.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
