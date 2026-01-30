"""Check for duplicate PDF files by filename and content hash.

Usage:
    uv run python check_duplicates.py [data_dir]
"""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

from src.config import DEFAULT_DATA_DIR


def hash_file(path: Path) -> str:
    """Return the SHA-256 hex digest of a file's contents."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def check_duplicates(data_dir: Path) -> bool:
    """Check for duplicate PDFs by name and content. Returns True if unique."""
    pdf_files = sorted(data_dir.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {data_dir}")
        return True

    print(f"Found {len(pdf_files)} PDF file(s) in {data_dir}\n")

    names = defaultdict(list)
    for pdf in pdf_files:
        names[pdf.name].append(pdf)

    has_duplicates = False

    name_dupes = {name: paths for name, paths in names.items() if len(paths) > 1}
    if name_dupes:
        has_duplicates = True
        print("Duplicate filenames:")
        for name, paths in name_dupes.items():
            print(f"  {name}:")
            for p in paths:
                print(f"    - {p}")
        print()

    hashes = defaultdict(list)
    for pdf in pdf_files:
        file_hash = hash_file(pdf)
        hashes[file_hash].append(pdf)

    content_dupes = {h: paths for h, paths in hashes.items() if len(paths) > 1}
    if content_dupes:
        has_duplicates = True
        print("Duplicate content (identical files):")
        for file_hash, paths in content_dupes.items():
            print(f"  SHA-256: {file_hash[:16]}...")
            for p in paths:
                print(f"    - {p.name}")
        print()

    if not has_duplicates:
        print("All PDF files are unique (no duplicate names or content).")

    return not has_duplicates


def main() -> None:
    """Run the duplicate check."""
    parser = argparse.ArgumentParser(
        description="Check for duplicate PDF files by name and content.",
    )
    parser.add_argument(
        "data_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Directory to scan (default: {DEFAULT_DATA_DIR})",
    )
    args = parser.parse_args()

    if not args.data_dir.is_dir():
        print(f"Error: '{args.data_dir}' is not a valid directory.")
        raise SystemExit(1)

    all_unique = check_duplicates(args.data_dir)
    raise SystemExit(0 if all_unique else 1)


if __name__ == "__main__":
    main()
