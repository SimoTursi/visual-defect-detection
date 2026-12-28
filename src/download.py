"""Download the chosen MVTec AD categories into data/raw/.

Data: MVTec AD, Bergmann et al., CC BY-NC-SA 4.0 (non-commercial use only).
https://www.mvtec.com/company/research/datasets/mvtec-ad

Run with: python -m src.download
"""

import tarfile
import tempfile
from pathlib import Path

import requests

from src.config import CATEGORIES, RAW_DIR

BASE_URL = "https://mvtec-datasets.com/datasets/mvtec_anomaly_detection"
EXPECTED_FOLDERS = ("train", "test", "ground_truth")
CHUNK_BYTES = 1024 * 1024


def is_complete(folder: Path) -> bool:
    """True if a category folder has the three parts we need."""
    return all((folder / name).is_dir() for name in EXPECTED_FOLDERS)


def fetch(url: str, target: Path) -> None:
    """Download a file in small pieces, so it never has to fit in memory."""
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        expected = int(response.headers.get("Content-Length", 0))
        done, next_report = 0, 10
        with target.open("wb") as file:
            for chunk in response.iter_content(CHUNK_BYTES):
                file.write(chunk)
                done += len(chunk)
                if expected and 100 * done / expected >= next_report:
                    print(f"  {next_report}%", end=" ", flush=True)
                    next_report += 10
    print()
    if expected and done != expected:
        raise OSError(f"Incomplete download: {done} of {expected} bytes from {url}")


def extract(archive: Path, category: str, raw_dir: Path) -> Path:
    """Extract an archive and move the category into place only if it is complete.

    Working in a temporary folder means an interrupted run never leaves a half-filled category.
    """
    final = raw_dir / category
    if final.exists():
        raise FileExistsError(f"{final} exists but is incomplete: check it and remove it first")
    with tempfile.TemporaryDirectory(dir=raw_dir) as tmp:
        with tarfile.open(archive, "r:xz") as tar:
            tar.extractall(tmp, filter="data")  # "data" blocks unsafe paths
        extracted = Path(tmp) / category
        if not is_complete(extracted):
            raise ValueError(f"{archive.name} does not contain the expected folders")
        extracted.rename(final)
    return final


def count_images(folder: Path) -> dict[str, int]:
    """Count images: good for training, good for testing, defective for testing."""
    test_good = len(list((folder / "test" / "good").glob("*.png")))
    test_all = len(list((folder / "test").glob("*/*.png")))
    return {
        "train_good": len(list((folder / "train" / "good").glob("*.png"))),
        "test_good": test_good,
        "test_defective": test_all - test_good,
    }


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for category in CATEGORIES:
        folder = RAW_DIR / category
        if is_complete(folder):
            print(f"{category}: already there, skipped")
        else:
            print(f"{category}: downloading")
            with tempfile.TemporaryDirectory(dir=RAW_DIR) as tmp:
                archive = Path(tmp) / f"{category}.tar.xz"
                fetch(f"{BASE_URL}/{category}.tar.xz", archive)
                print("  extracting")
                extract(archive, category, RAW_DIR)
        print(f"  {count_images(folder)}")


if __name__ == "__main__":
    main()
