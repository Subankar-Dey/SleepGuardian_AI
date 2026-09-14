# training/search_slp_pose_order.py

from __future__ import annotations

import argparse
from pathlib import Path


SEARCH_EXTENSIONS = {
    ".md",
    ".markdown",
    ".txt",
    ".rst",
    ".py",
    ".m",
    ".matlab",
}

FILENAME_TERMS = (
    "readme",
    "slp",
    "pose",
    "posture",
    "label",
    "annot",
    "metadata",
    "protocol",
    "category",
    "class",
    "mapping",
)

CONTENT_TERMS = (
    "supine",
    "left lying",
    "right lying",
    "left-lying",
    "right-lying",
    "posture",
    "pose",
    "uncover",
    "cover1",
    "cover2",
    "image_000001",
    "image_000015",
    "image_000016",
    "image_000030",
    "image_000031",
    "image_000045",
    "1-15",
    "16-30",
    "31-45",
    "1:15",
    "16:30",
    "31:45",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Search SLP documentation/source for explicit RGB "
            "image-index posture ordering."
        )
    )
    parser.add_argument("dataset_root", type=Path)
    parser.add_argument("--context", type=int, default=2)
    return parser.parse_args()


def filename_is_relevant(path: Path) -> bool:
    name = path.name.lower()
    return any(term in name for term in FILENAME_TERMS)


def line_matches(line: str) -> list[str]:
    lowered = line.lower()
    return [term for term in CONTENT_TERMS if term in lowered]


def print_context(lines: list[str], index: int, context: int) -> None:
    start = max(0, index - context)
    end = min(len(lines), index + context + 1)

    for line_index in range(start, end):
        marker = ">>" if line_index == index else "  "
        print(f"{marker} {line_index + 1}: {lines[line_index].rstrip()}")


def inspect_text_file(path: Path, context: int) -> int:
    try:
        text = path.read_text(
            encoding="utf-8",
            errors="replace",
        )
    except OSError as error:
        print(f"Could not read {path}: {error}")
        return 0

    lines = text.splitlines()
    match_count = 0

    for index, line in enumerate(lines):
        terms = line_matches(line)

        if not terms:
            continue

        match_count += 1
        print(f"\nFile: {path}")
        print(f"Matched terms: {terms}")
        print_context(lines, index, context)

    return match_count


def main() -> None:
    parser_args = parse_args()
    root = parser_args.dataset_root.expanduser().resolve()

    if not root.is_dir():
        raise NotADirectoryError(f"Dataset root not found: {root}")

    files = [
        path for path in root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in SEARCH_EXTENSIONS
        and path.name.lower() != "labeltms_rgb.mat"
    ]

    relevant_files = [
        path for path in files
        if filename_is_relevant(path)
    ]

    print(f"Dataset root: {root}")
    print("\n=== Candidate README/documentation/source files ===")

    if relevant_files:
        for path in sorted(relevant_files):
            print(path.relative_to(root))
    else:
        print("No filename-matched documentation/source files found.")

    print("\n=== Matching documentation/source evidence ===")

    total_matches = 0

    for path in sorted(files):
        total_matches += inspect_text_file(
            path,
            parser_args.context,
        )

    if total_matches == 0:
        print("No relevant posture-order evidence found.")

    print("\n=== Explicit mapping assessment ===")
    print(
        "This script does not infer or assume a mapping. "
        "Review the evidence above for an explicit statement connecting "
        "image indices 1..45 to supine, left lying, and right lying."
    )
    print(
        "The labelTms_RGB.mat timestamp file is intentionally excluded "
        "and must not be used for posture labels."
    )


if __name__ == "__main__":
    main()
