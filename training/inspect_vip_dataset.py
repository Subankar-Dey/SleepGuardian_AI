# training/inspect_vip_dataset.py

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".rst",
    ".csv",
    ".json",
    ".py",
}

POSTURE_TERMS = (
    "supine",
    "left",
    "right",
    "posture",
    "pose",
    "category",
    "label",
    "class",
)

MAPPING_TERMS = (
    "supine",
    "left side",
    "right side",
    "left-side",
    "right-side",
    "posture",
    "category",
    "label",
    "class",
    "image_000001",
    "sample",
    "frame",
)

TARGET_NAMES = {
    "train",
    "valid",
    "test1",
    "test2",
    "rgb",
    "ir",
    "joints_gt_rgb.mat",
    "joints_gt_ir.mat",
    "align_ptr_rgb.npy",
    "align_ptr_ir.npy",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only inspection of local VIP/SLP dataset evidence "
            "for Supine, Left Side, and Right Side labels."
        )
    )
    parser.add_argument(
        "--root",
        required=True,
        type=Path,
        help="Local VIP/SLP dataset root.",
    )
    parser.add_argument(
        "--text-context",
        type=int,
        default=1,
        help="Number of surrounding text lines to print.",
    )
    return parser.parse_args()


def safe_value(value, limit: int = 800):
    if isinstance(value, np.ndarray):
        if value.size > 40:
            value = value.reshape(-1)[:40]
        value = value.tolist()

    text = repr(value)

    if len(text) > limit:
        return text[:limit] + "...[truncated]"

    return text


def print_heading(title: str) -> None:
    print(f"\n=== {title} ===")


def is_relevant_name(path: Path) -> bool:
    name = path.name.lower()

    return (
        name in TARGET_NAMES
        or path.suffix.lower() in {
            ".mat",
            ".npy",
            ".txt",
            ".md",
            ".rst",
            ".csv",
            ".json",
            ".py",
        }
    )


def print_structure(root: Path) -> None:
    print_heading("Dataset structure")

    immediate = sorted(root.iterdir())

    for path in immediate:
        suffix = "/" if path.is_dir() else ""
        print(f"{path.name}{suffix}")

    print("\nRepresentative relevant paths:")

    relevant = [
        path
        for path in root.rglob("*")
        if is_relevant_name(path)
    ]

    for path in sorted(relevant)[:100]:
        relative = path.relative_to(root)
        print(relative)

    if len(relevant) > 100:
        print(
            f"... {len(relevant) - 100} additional relevant paths omitted"
        )


def inspect_mat(path: Path) -> None:
    print_heading(f"MAT file: {path.relative_to(path.parents[0])}")

    try:
        from scipy.io import loadmat
    except ImportError:
        print("SciPy is not installed; MAT files cannot be inspected.")
        return

    try:
        data = loadmat(
            str(path),
            squeeze_me=False,
            struct_as_record=False,
        )
    except Exception as error:
        print(f"Could not read MAT file: {error}")
        return

    visible_keys = [
        key
        for key in data
        if not key.startswith("__")
    ]

    if not visible_keys:
        print("No user variables found.")
        return

    for key in visible_keys:
        value = data[key]

        print(f"\nVariable: {key}")
        print(f"  type: {type(value).__name__}")
        print(f"  shape: {getattr(value, 'shape', None)}")
        print(f"  dtype: {getattr(value, 'dtype', None)}")
        print(f"  sample: {safe_value(value)}")

        lowered = key.lower()

        if any(term in lowered for term in POSTURE_TERMS):
            print(
                "  NOTE: variable name contains a posture/label-related "
                "term; inspect manually."
            )

        if isinstance(value, np.ndarray):
            text = safe_value(value).lower()

            if any(
                term in text
                for term in (
                    "supine",
                    "left",
                    "right",
                    "posture",
                    "class",
                    "label",
                )
            ):
                print(
                    "  NOTE: representative values contain a possible "
                    "posture/label term; inspect manually."
                )


def inspect_npy(path: Path) -> None:
    print_heading(f"NPY file: {path}")

    try:
        value = np.load(
            path,
            allow_pickle=False,
        )
    except Exception as error:
        print(f"Could not read NPY file: {error}")
        return

    print(f"shape: {value.shape}")
    print(f"dtype: {value.dtype}")
    print(f"sample: {safe_value(value)}")

    name = path.name.lower()

    if "align" in name:
        print(
            "Interpretation hint: filename indicates alignment data; "
            "no posture meaning is assumed."
        )

    if value.dtype.kind in {"U", "S", "O"}:
        print(
            "NOTE: this array may contain text/object-like values; "
            "inspect the printed sample for labels."
        )
    else:
        print(
            "Numeric values alone do not establish posture categories."
        )


def matching_text_lines(
    path: Path,
) -> list[tuple[int, str, list[str]]]:
    try:
        lines = path.read_text(
            encoding="utf-8",
            errors="replace",
        ).splitlines()
    except OSError as error:
        print(f"Could not read {path}: {error}")
        return []

    matches = []

    for line_number, line in enumerate(lines, start=1):
        lowered = line.lower()

        terms = [
            term
            for term in MAPPING_TERMS
            if term in lowered
        ]

        if terms:
            matches.append(
                (
                    line_number,
                    line,
                    terms,
                )
            )

    return matches


def print_text_evidence(root: Path) -> list[tuple[Path, int, str]]:
    print_heading("Text and source-code evidence")

    evidence = []

    files = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in TEXT_EXTENSIONS
    ]

    for path in sorted(files):
        matches = matching_text_lines(path)

        if not matches:
            continue

        print(f"\nFile: {path.relative_to(root)}")

        try:
            lines = path.read_text(
                encoding="utf-8",
                errors="replace",
            ).splitlines()
        except OSError:
            continue

        for line_number, line, terms in matches[:30]:
            print(
                f"  line {line_number}; "
                f"terms={terms}; "
                f"{line.strip()}"
            )
            evidence.append((path, line_number, line))

        if len(matches) > 30:
            print(
                f"  ... {len(matches) - 30} additional matches omitted"
            )

    if not evidence:
        print("No relevant text/source evidence found.")

    return evidence


def find_explicit_mapping_evidence(
    evidence: list[tuple[Path, int, str]],
) -> list[tuple[Path, int, str]]:
    """Find only strongly explicit mapping-like statements.

    This intentionally does not treat folder names, numeric ordering,
    timestamps, joint coordinates, or generic posture words as proof.
    """
    patterns = (
        re.compile(
            r"(supine).{0,100}"
            r"(1\s*[-:]\s*15|15\s*frames?|15\s*samples?)",
            re.I,
        ),
        re.compile(
            r"(left).{0,100}"
            r"(16\s*[-:]\s*30|15\s*frames?|15\s*samples?)",
            re.I,
        ),
        re.compile(
            r"(right).{0,100}"
            r"(31\s*[-:]\s*45|15\s*frames?|15\s*samples?)",
            re.I,
        ),
        re.compile(
            r"(image|sample|frame).{0,80}"
            r"(supine|left\s+side|right\s+side)",
            re.I,
        ),
        re.compile(
            r"(supine|left\s+side|right\s+side).{0,80}"
            r"(image|sample|frame)",
            re.I,
        ),
    )

    matches = []

    for path, line_number, line in evidence:
        if any(pattern.search(line) for pattern in patterns):
            matches.append((path, line_number, line))

    return matches


def inspect_target_files(root: Path) -> None:
    print_heading("Target metadata files")

    target_names = {
        "joints_gt_rgb.mat",
        "joints_gt_ir.mat",
        "align_ptr_rgb.npy",
        "align_ptr_ir.npy",
        "labeltms_rgb.mat",
        "labeltms_ir.mat",
    }

    found = [
        path
        for path in root.rglob("*")
        if path.is_file()
        and path.name.lower() in target_names
    ]

    if not found:
        print("No requested target metadata files were found.")
        return

    for path in sorted(found):
        if path.suffix.lower() == ".mat":
            inspect_mat(path)
        elif path.suffix.lower() == ".npy":
            inspect_npy(path)


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(
            f"Dataset root does not exist: {root}"
        )

    print(f"Dataset root: {root}")
    print_structure(root)
    inspect_target_files(root)

    evidence = print_text_evidence(root)
    explicit = find_explicit_mapping_evidence(evidence)

    print_heading("Posture mapping verdict")

    if explicit:
        print("A) VERIFIED MAPPING FOUND")
        print(
            "The following lines contain explicit mapping-like evidence. "
            "They must still be reviewed manually:"
        )

        for path, line_number, line in explicit:
            print(
                f"{path.relative_to(root)}:"
                f"{line_number}: {line.strip()}"
            )

        print(
            "\nNo mapping was inferred from numeric ordering, folder names, "
            "timestamps, joint arrays, or alignment arrays."
        )
    else:
        print("B) NO VERIFIED MAPPING FOUND")
        print(
            "The script inspected relevant directories, requested MAT/NPY "
            "files, and README/TXT/CSV/JSON/PY text and source files."
        )
        print(
            "No explicit sample/image/frame-to-posture mapping was found."
        )
        print(
            "The following assumptions were intentionally not made:"
        )
        print(
            "  - 1–15 = Supine, 16–30 = Left Side, 31–45 = Right Side"
        )
        print(
            "  - cover1/cover2/uncover represent posture"
        )
        print(
            "  - joints_gt files contain posture labels"
        )
        print(
            "  - align_*.npy files contain posture labels"
        )
        print(
            "Valid labels still require official category annotations, "
            "explicit source-code mapping, or manual labeling."
        )


if __name__ == "__main__":
    main()
