"""Read-only inspection of an SLP dataset directory.

This script intentionally does not assume a particular SLP layout, label code,
annotation format, or modality naming convention. It reports observations that
can be used to design a later preparation pipeline.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


DEFAULT_MAX_DEPTH = 3
DEFAULT_REPRESENTATIVE_LIMIT = 5

ANNOTATION_TERMS = (
    "annot", "label", "class", "ground", "truth", "target", "metadata",
    "caption", "csv", "json", "xml", "yaml", "yml", "mat", "txt",
)
MODALITY_TERMS = {
    "RGB": ("rgb", "color", "colour", "visible"),
    "IR": ("ir", "infrared"),
    "LWIR": ("lwir", "thermal", "therm", "heat"),
}
SUBJECT_PATTERNS = (
    re.compile(r"^(?:subject|sub|person|participant|user|patient|p)[_-]?[0-9]+$", re.I),
    re.compile(r"^(?:s|sub|p)[0-9]{1,4}$", re.I),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="Path to the local SLP dataset")
    parser.add_argument("--max-depth", type=int, default=DEFAULT_MAX_DEPTH)
    parser.add_argument("--examples", type=int, default=DEFAULT_REPRESENTATIVE_LIMIT)
    return parser.parse_args()


def relative_depth(path: Path, root: Path) -> int:
    return len(path.relative_to(root).parts)


def likely_subject(value: str) -> bool:
    return any(pattern.match(value) for pattern in SUBJECT_PATTERNS)


def likely_annotation(path: Path) -> bool:
    text = " ".join(path.parts).lower()
    return any(term in text for term in ANNOTATION_TERMS)


def likely_modality(path: Path) -> list[str]:
    text = " ".join(path.parts).lower()
    return [
        modality
        for modality, terms in MODALITY_TERMS.items()
        if any(term in text for term in terms)
    ]


def print_heading(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> int:
    args = parse_args()
    root = args.dataset.expanduser().resolve()

    if not root.exists():
        print(f"ERROR: dataset path does not exist: {root}")
        return 2
    if not root.is_dir():
        print(f"ERROR: dataset path is not a directory: {root}")
        return 2
    if args.max_depth < 0 or args.examples < 0:
        print("ERROR: --max-depth and --examples must be non-negative")
        return 2

    files = [path for path in root.rglob("*") if path.is_file()]
    directories = [path for path in root.rglob("*") if path.is_dir()]
    extension_counts = Counter(
        path.suffix.lower() or "[no extension]" for path in files
    )

    print(f"Dataset root: {root}")
    print_heading("Total counts")
    print(f"Files: {len(files)}")
    print(f"Directories: {len(directories)}")

    print_heading("Top-level folders")
    top_level = sorted(path for path in root.iterdir() if path.is_dir())
    if top_level:
        for path in top_level:
            print(path.name)
    else:
        print("[none]")

    print_heading(f"Nested folder structure (depth <= {args.max_depth})")
    visible_dirs = sorted(
        [root] + [path for path in directories if relative_depth(path, root) <= args.max_depth],
        key=lambda path: (relative_depth(path, root), str(path).lower()),
    )
    for path in visible_dirs:
        depth = relative_depth(path, root)
        indent = "  " * depth
        print(f"{indent}{path.name if path != root else root.name}/")

    print_heading("File extensions and counts")
    if extension_counts:
        for extension, count in sorted(extension_counts.items()):
            print(f"{extension}: {count}")
    else:
        print("[none]")

    print_heading("Representative filenames")
    for extension in sorted(extension_counts):
        matches = sorted(
            path for path in files
            if (path.suffix.lower() or "[no extension]") == extension
        )[: args.examples]
        print(f"{extension}:")
        for path in matches:
            print(f"  {path.relative_to(root)}")

    annotation_files = [path for path in files if likely_annotation(path)]
    print_heading("Likely annotation/label files (name/path heuristic only)")
    if annotation_files:
        for path in sorted(annotation_files):
            print(path.relative_to(root))
    else:
        print("[none found by heuristic]")

    modality_matches: dict[str, list[Path]] = {key: [] for key in MODALITY_TERMS}
    for path in files + directories:
        for modality in likely_modality(path):
            modality_matches[modality].append(path)

    print_heading("Likely modality folders/files (name/path heuristic only)")
    for modality, matches in modality_matches.items():
        print(f"{modality}: {len(matches)} matches")
        for path in sorted(matches)[: args.examples]:
            suffix = "/" if path.is_dir() else ""
            print(f"  {path.relative_to(root)}{suffix}")

    subject_values = sorted({
        part
        for path in files + directories
        for part in path.relative_to(root).parts
        if likely_subject(part)
    })
    print_heading("Possible subject identifiers (name heuristic only)")
    if subject_values:
        print(f"Count: {len(subject_values)}")
        print("Values: " + ", ".join(subject_values))
    else:
        print("[none found by heuristic]")

    print_heading("Machine-readable summary")
    summary = {
        "dataset_root": str(root),
        "file_count": len(files),
        "directory_count": len(directories),
        "top_level_folders": [path.name for path in top_level],
        "extension_counts": dict(sorted(extension_counts.items())),
        "likely_annotation_files": [str(path.relative_to(root)) for path in sorted(annotation_files)],
        "likely_modality_matches": {
            modality: [str(path.relative_to(root)) for path in sorted(matches)]
            for modality, matches in modality_matches.items()
        },
        "possible_subject_identifiers": subject_values,
    }
    print(json.dumps(summary, indent=2))
    print("\nNOTE: Heuristic matches are observations, not verified dataset semantics.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
