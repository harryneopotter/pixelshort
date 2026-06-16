import os
import hashlib
from pathlib import Path
from collections import defaultdict

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(directory: str, max_images: int = None, verbose: bool = False) -> list[tuple[str, str]]:
    found = []
    subdir_counts = defaultdict(int)  # track images per subdirectory

    for root, _, files in os.walk(directory):
        for fname in files:
            if Path(fname).suffix.lower() in EXTENSIONS:
                full_path = os.path.join(root, fname)
                found.append(full_path)
                # Track subdirectory relative to base
                rel_dir = os.path.relpath(root, directory)
                subdir_counts[rel_dir] += 1

    found.sort()  # deterministic order — same folder = same order every run

    if verbose:
        print("\n── Subdirectories Scanned ──────────────────────────────────\n")
        sorted_dirs = sorted(subdir_counts.items())
        for subdir, count in sorted_dirs:
            indent = "  " if subdir != "." else ""
            display_name = subdir if subdir != "." else "<root>"
            print(f"{indent}📁 {display_name}: {count} images")
        print(f"\n  Total: {len(found)} images\n")

    if max_images is not None:
        found = found[:max_images]

    return [(p, sha256(p)) for p in found]
