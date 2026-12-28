"""Settings shared by the whole project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
SPLIT_FILE = ROOT / "data" / "processed" / "split.csv"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

CATEGORIES = ("bottle", "pill", "capsule")

SEED = 42
# Share of train/good never shown to the models: it helps choose the alert threshold.
THRESHOLD_HOLDOUT = 0.15
IMAGE_SIZE = 224

# Photos that show the same physical part twice, found with src/duplicates.py and checked by eye.
# They always stay in the same part of the split.
SAME_PART_PAIRS = (
    ("pill/test/pill_type/002.png", "pill/test/pill_type/004.png"),
    ("bottle/train/good/069.png", "bottle/train/good/070.png"),
)

CREDIT = (
    "Images from MVTec AD, Bergmann et al., CC BY-NC-SA 4.0, "
    "https://www.mvtec.com/company/research/datasets/mvtec-ad\n"
    "This figure is shared under the same licence."
)
