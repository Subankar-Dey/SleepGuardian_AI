"""Create contact sheets for auditing existing posture pseudo-labels.

This utility reuses the discovery logic from train_posture_model.py. It only
reads dataset files and writes contact sheets to the requested output folder.
It never changes labels, datasets, or model files.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
import sys

from PIL import Image, ImageDraw, ImageFont

try:
    from training.train_posture_model import (
        CLASS_ORDER,
        discover_slp,
        discover_vip,
    )
except ModuleNotFoundError as error:
    if error.name != "training":
        raise
    # Supports: python training/audit_posture_labels.py ...
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from train_posture_model import (  # type: ignore[no-redef]
        CLASS_ORDER,
        discover_slp,
        discover_vip,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit SLP and IEEE VIP posture pseudo-labels."
    )
    parser.add_argument("--slp-root", type=Path, required=True)
    parser.add_argument("--vip-root", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/posture_label_audit"),
    )
    parser.add_argument("--samples-per-class", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def collect_records(slp_root: Path, vip_root: Path) -> list[dict]:
    records, _ = discover_slp(slp_root)
    for split in ("train", "valid", "test1", "test2"):
        vip_records, _ = discover_vip(vip_root, split)
        records.extend(vip_records)

    for record in records:
        record["label_name"] = CLASS_ORDER[record["label"]]
    return records


def choose_samples(
    records: list[dict],
    samples_per_class: int,
    seed: int,
) -> dict[str, list[dict]]:
    if samples_per_class <= 0:
        raise ValueError("--samples-per-class must be positive.")

    rng = random.Random(seed)
    selected: dict[str, list[dict]] = {name: [] for name in CLASS_ORDER}

    for label in CLASS_ORDER:
        candidates = [
            record for record in records
            if record["label_name"] == label
        ]
        rng.shuffle(candidates)
        selected[label] = candidates[:samples_per_class]

    return selected


def _fit_thumbnail(image: Image.Image, size: int) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), "#20252b")
    canvas.paste(
        image,
        ((size - image.width) // 2, (size - image.height) // 2),
    )
    return canvas


def create_contact_sheet(
    records: list[dict],
    output_path: Path,
    label: str,
    thumbnail_size: int = 220,
    columns: int = 3,
) -> None:
    if not records:
        return

    rows = (len(records) + columns - 1) // columns
    label_height = 92
    margin = 16
    title_height = 48
    width = columns * thumbnail_size + (columns + 1) * margin
    height = title_height + rows * (thumbnail_size + label_height + margin)
    sheet = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 14)
        title_font = ImageFont.truetype("arial.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
        title_font = font

    draw.text((margin, 12), f"Assigned label: {label}", fill="black", font=title_font)

    for index, record in enumerate(records):
        x = margin + (index % columns) * (thumbnail_size + margin)
        y = title_height + (index // columns) * (thumbnail_size + label_height + margin)
        path = Path(record["image"])

        try:
            with Image.open(path) as source:
                sheet.paste(_fit_thumbnail(source, thumbnail_size), (x, y))
        except (OSError, ValueError) as error:
            draw.rectangle((x, y, x + thumbnail_size, y + thumbnail_size), fill="#552222")
            draw.text((x + 8, y + 8), f"Unreadable\n{error}", fill="white", font=font)

        metadata = (
            f"dataset: {record['dataset']} | split: {record['split']}\n"
            f"subject: {record['subject']} | modality: {record['modality']}\n"
            f"cover: {record.get('cover_condition', '')} | sequence: {record['sequence']}\n"
            f"assigned: {label}\n"
            f"image: {path}"
        )
        draw.multiline_text((x, y + thumbnail_size + 5), metadata, fill="black", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path)


def main() -> None:
    args = parse_args()
    records = collect_records(args.slp_root, args.vip_root)
    selected = choose_samples(records, args.samples_per_class, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    manifest = []
    for label, samples in selected.items():
        output_path = args.output_dir / f"{label.lower().replace(' ', '_')}_samples.png"
        create_contact_sheet(samples, output_path, label)
        for record in samples:
            manifest.append({
                "dataset": record["dataset"],
                "split": record["split"],
                "subject": record["subject"],
                "modality": record["modality"],
                "cover_condition": record.get("cover_condition", ""),
                "source_sequence": record["sequence"],
                "image_path": str(record["image"]),
                "assigned_label": label,
                "contact_sheet": str(output_path),
            })

    with (args.output_dir / "manifest.json").open("w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)

    print(f"Collected {len(records)} records.")
    print(f"Wrote audit output to {args.output_dir}")


if __name__ == "__main__":
    main()
