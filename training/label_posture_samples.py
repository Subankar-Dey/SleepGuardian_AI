"""Resumable one-image-at-a-time manual posture labeling tool.

Keys: 1 Supine, 2 Left Side, 3 Right Side, U uncertain/exclude,
B undo the previous decision, Q save and quit.

The manifest and annotation CSV are separate from source datasets.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageTk

LABELS = {"1": "Supine", "2": "Left Side", "3": "Right Side"}
UNCERTAIN = "Uncertain/Exclude"
OUTPUT_FIELDS = [
    "image_path",
    "dataset",
    "split",
    "subject",
    "modality",
    "cover_condition",
    "source_sequence",
    "assigned_label",
    "manual_label",
    "decision",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Audit manifest JSON or CSV")
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("outputs/posture_label_audit/manual_labels.csv"),
    )
    parser.add_argument("--max-size", type=int, default=900)
    return parser.parse_args()


def load_manifest(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError("JSON manifest must contain a list of records.")
        return [dict(record) for record in data]

    with path.open("r", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def load_annotations(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8", newline="") as stream:
        return {
            row["image_path"]: row
            for row in csv.DictReader(stream)
            if row.get("image_path")
        }


def write_annotations(path: Path, annotations: dict[str, dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows(annotations.values())


class Labeler:
    def __init__(self, manifest: list[dict], output_csv: Path, max_size: int) -> None:
        self.records = [
            record for record in manifest
            if record.get("image_path")
        ]
        self.output_csv = output_csv
        self.max_size = max_size
        self.annotations = load_annotations(output_csv)
        self.position = 0
        self.history: list[str] = []

        self.root = tk.Tk()
        self.root.title("SleepGuardian-AI manual posture labeling")
        self.root.bind("<Key>", self.handle_key)
        self.image_label = tk.Label(self.root)
        self.image_label.pack(padx=12, pady=12)
        self.info = tk.Label(self.root, justify="left", anchor="w")
        self.info.pack(fill="x", padx=12)
        self.status = tk.Label(self.root, anchor="w")
        self.status.pack(fill="x", padx=12, pady=(4, 12))
        self.photo = None
        self.show_next_unlabeled()

    def show_next_unlabeled(self) -> None:
        while self.position < len(self.records):
            path = str(self.records[self.position]["image_path"])
            if path not in self.annotations:
                self.show_current()
                return
            self.position += 1
        self.image_label.configure(image="", text="All manifest records are labeled.")
        self.info.configure(text="Press Q to save and quit.")
        self.status.configure(text=f"Saved {len(self.annotations)} decisions to {self.output_csv}")

    def show_current(self) -> None:
        record = self.records[self.position]
        path = Path(record["image_path"])
        try:
            image = Image.open(path).convert("RGB")
            image.thumbnail((self.max_size, self.max_size), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.image_label.configure(image=self.photo, text="")
        except (OSError, ValueError) as error:
            self.photo = None
            self.image_label.configure(image="", text=f"Unable to open image:\n{error}")

        metadata = (
            f"{self.position + 1}/{len(self.records)}\n"
            f"dataset={record.get('dataset', '')} | split={record.get('split', '')}\n"
            f"subject={record.get('subject', '')} | modality={record.get('modality', '')}\n"
            f"cover={record.get('cover_condition', '')} | sequence={record.get('source_sequence', record.get('sequence', ''))}\n"
            f"assigned label={record.get('assigned_label', '')}\n"
            f"image={path}\n\n"
            "1 Supine   2 Left Side   3 Right Side   U Uncertain/Exclude\n"
            "B Undo previous decision   Q Save and quit"
        )
        self.info.configure(text=metadata)
        self.status.configure(text=f"Saved {len(self.annotations)} decisions")

    def save_current(self, manual_label: str) -> None:
        record = self.records[self.position]
        path = str(record["image_path"])
        row = {field: "" for field in OUTPUT_FIELDS}
        row.update({
            "image_path": path,
            "dataset": record.get("dataset", ""),
            "split": record.get("split", ""),
            "subject": record.get("subject", ""),
            "modality": record.get("modality", ""),
            "cover_condition": record.get("cover_condition", ""),
            "source_sequence": record.get("source_sequence", record.get("sequence", "")),
            "assigned_label": record.get("assigned_label", ""),
            "manual_label": manual_label,
            "decision": "manual_label" if manual_label != UNCERTAIN else "exclude",
        })
        self.annotations[path] = row
        self.history.append(path)
        write_annotations(self.output_csv, self.annotations)
        self.position += 1
        self.show_next_unlabeled()

    def undo(self) -> None:
        if not self.history:
            return
        path = self.history.pop()
        self.annotations.pop(path, None)
        write_annotations(self.output_csv, self.annotations)
        self.position = next(
            (index for index, record in enumerate(self.records) if str(record["image_path"]) == path),
            self.position,
        )
        self.show_current()

    def handle_key(self, event: tk.Event) -> None:
        key = event.keysym.lower()
        if key in LABELS:
            self.save_current(LABELS[key])
        elif key == "u":
            self.save_current(UNCERTAIN)
        elif key == "b":
            self.undo()
        elif key == "q":
            write_annotations(self.output_csv, self.annotations)
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def main() -> None:
    args = parse_args()
    if args.max_size <= 0:
        raise ValueError("--max-size must be positive.")
    manifest = load_manifest(args.manifest)
    if not manifest:
        raise ValueError("Manifest contains no records.")
    Labeler(manifest, args.output_csv, args.max_size).run()


if __name__ == "__main__":
    main()
