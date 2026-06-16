import os
import hashlib
from pathlib import Path

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tiff", ".tif"}


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def scan(directory: str, max_images: int = None) -> list[tuple[str, str]]:
    found = []
    for root, _, files in os.walk(directory):
        for fname in files:
            if Path(fname).suffix.lower() in EXTENSIONS:
                found.append(os.path.join(root, fname))

    found.sort()  # deterministic order — same folder = same order every run

    if max_images is not None:
        found = found[:max_images]

    return [(p, sha256(p)) for p in found]
