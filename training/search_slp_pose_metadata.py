# training/search_slp_pose_metadata.py

from __future__ import annotations

import argparse
import re
from pathlib import Path


TEXT_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".json",
    ".xml",
    ".yaml",
    ".yml",
    ".tsv",
}

METADATA_NAME_TERMS = (
    "readme",
    "label",
    "annotation",
    "annot",
    "pose",
    "posture",
    "ground_truth",
    "groundtruth",
    "metadata",
    "mapping",
    "protocol",
    "class",
)

CONTENT_TERMS = (
    "supine",
    "left lying",
    "right lying",
    "left-lying",
    "right-lying",
    "posture",
    "pose",
    "image_000001",
    "image_000045",
    "cover1",
    "cover2",
    "joints_gt",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search a local SLP dataset for existing metadata describing "
            "the posture ordering of image_000001.png through "
            "image_000045.png."
        )
    )
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument(
        "--max-matches-per-file",
        type=int,
        default=20,
    )
    return parser.parse_args()


def likely_metadata_file(path: Path) -> bool:
    name = path.name.lower()
    return any(term in name for term in METADATA_NAME_TERMS)


def search_text_file(
    path: Path,
    max_matches: int,
) -> list[tuple[int, str, list[str]]]:
    results = []

    try:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line_number, line in enumerate(stream, start=1):
                lowered = line.lower()

                matched_terms = [
                    term for term in CONTENT_TERMS
                    if term in lowered
                ]

                if matched_terms:
                    results.append(
                        (line_number, line.rstrip(), matched_terms)
                    )

                if len(results) >= max_matches:
                    break
    except (OSError, UnicodeError) as error:
        print(f"Could not read {path}: {error}")

    return results


def inspect_mat_file(path: Path) -> None:
    try:
        from scipy.io import loadmat
    except ImportError:
        print("SciPy is unavailable; MAT keys were not inspected.")
        return

    try:
        data = loadmat(str(path), variable_names=None)
    except Exception as error:
        print(f"Could not read MAT file {path}: {error}")
        return

    print(f"\nMAT file: {path}")
    for key, value in data.items():
        if key.startswith("__"):
            continue

        shape = getattr(value, "shape", None)
        dtype = getattr(value, "dtype", None)
        print(f"  key={key!r}, shape={shape}, dtype={dtype}")


def inspect_filename_evidence(
    files: list[Path],
) -> None:
    print("\n=== Filename evidence containing pose/label terms ===")

    matches = [
        path for path in files
        if likely_metadata_file(path)
    ]

    if not matches:
        print("No likely metadata filenames found.")
        return

    for path in sorted(matches):
        print(path)


def inspect_text_evidence(
    files: list[Path],
    max_matches: int,
) -> None:
    print("\n=== Text-content evidence ===")

    found = False

    for path in sorted(files):
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue

        matches = search_text_file(path, max_matches)

        if not matches:
            continue

        found = True
        print(f"\nFile: {path}")

        for line_number, line, terms in matches:
            print(
                f"  line {line_number}; "
                f"terms={terms}; "
                f"text={line}"
            )

    if not found:
        print("No matching text evidence found.")


def inspect_image_names(root: Path) -> None:
    print("\n=== Image filename evidence ===")

    pattern = re.compile(r"image_(\d+)\.(png|jpg|jpeg)$", re.I)
    matches = []

    for path in root.rglob("*"):
        if not path.is_file():
            continue

        match = pattern.fullmatch(path.name)
        if match:
            matches.append((path, int(match.group(1))))

    if not matches:
        print("No image_XXXXXX files found.")
        return

    grouped = {}

    for path, index in matches:
        grouped.setdefault(index, []).append(path)

    for index in sorted(grouped):
        examples = grouped[index][:5]
        print(
            f"index={index:06d}: "
            + ", ".join(str(path) for path in examples)
        )


def main() -> None:
    args = parse_args()
    root = args.dataset_root.expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(f"Dataset directory not found: {root}")

    files = [path for path in root.rglob("*") if path.is_file()]

    print(f"Dataset root: {root}")
    print(f"Total files: {len(files)}")

    print("\n=== Candidate metadata/documentation files ===")
    candidates = [
        path for path in files
        if likely_metadata_file(path)
        or path.suffix.lower() in TEXT_EXTENSIONS
    ]

    if candidates:
        for path in sorted(candidates):
            print(path)
    else:
        print("No candidate metadata/documentation files found.")

    inspect_filename_evidence(files)
    inspect_text_evidence(files, args.max_matches_per_file)
    inspect_image_names(root)

    print("\n=== MAT files and variables ===")
    mat_files = [
        path for path in files
        if path.suffix.lower() == ".mat"
    ]

    if mat_files:
        for path in sorted(mat_files):
            inspect_mat_file(path)
    else:
        print("No MAT files found.")

    print("\n=== Conclusion ===")
    print(
        "This script reports filename, text, and MAT-variable evidence only."
    )
    print(
        "It does not infer posture ordering, map cover folders to postures, "
        "or generate pose_order.json."
    )
    print(
        "A posture mapping is justified only if explicit evidence in the "
        "printed output identifies image indices 1..45."
    )


if __name__ == "__main__":
    main()
