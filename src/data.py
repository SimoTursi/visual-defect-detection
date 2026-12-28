"""Find the images on disk and load them as tensors."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from src.config import IMAGE_SIZE, RAW_DIR


def list_images(category: str, raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    """One row per image. Paths are relative to raw_dir, so the table works on any computer."""
    rows = []
    for path in sorted((raw_dir / category).glob("t*/*/*.png")):
        source, defect_type = path.parts[-3], path.parts[-2]
        mask = ""
        if defect_type != "good":
            mask_path = raw_dir / category / "ground_truth" / defect_type / f"{path.stem}_mask.png"
            if not mask_path.exists():
                raise FileNotFoundError(f"Missing mask for {path}")
            mask = mask_path.relative_to(raw_dir).as_posix()
        rows.append(
            {
                "category": category,
                "source": source,
                "defect_type": defect_type,
                "label": int(defect_type != "good"),
                "path": path.relative_to(raw_dir).as_posix(),
                "mask_path": mask,
            }
        )
    if not rows:
        raise FileNotFoundError(f"No images for {category} in {raw_dir}: run `make data` first")
    return pd.DataFrame(rows)


def image_to_tensor(image: Image.Image, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Turn a photo into a (3, size, size) tensor with values from 0 to 1.

    The app uses it too: a photo must be prepared exactly as in the tests, or scores change.
    """
    resized = image.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(resized, dtype=np.float32) / 255).permute(2, 0, 1)


def load_image(path: Path, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Load a photo from disk, ready for the models."""
    with Image.open(path) as image:
        return image_to_tensor(image, size)


def load_mask(path: Path | None, size: int = IMAGE_SIZE) -> torch.Tensor:
    """Load a mask as a (1, size, size) tensor: 1 = defect, 0 = fine. No path means no defect."""
    if path is None:
        return torch.zeros(1, size, size)
    with Image.open(path) as image:
        binary = image.convert("L").point(lambda value: 255 if value else 0)
        # Average each area, then call it "defect" if at least half of it is defective.
        resized = binary.resize((size, size), Image.Resampling.BOX)
    return torch.from_numpy((np.array(resized) >= 128).astype(np.float32)).unsqueeze(0)


class DefectDataset(Dataset):
    """Serve images, labels and masks for one category and one part of the split."""

    def __init__(
        self,
        split: pd.DataFrame,
        category: str,
        part: str,
        raw_dir: Path = RAW_DIR,
        size: int = IMAGE_SIZE,
    ) -> None:
        chosen = (split["category"] == category) & (split["part"] == part)
        self.table = split[chosen].reset_index(drop=True)
        if self.table.empty:
            raise ValueError(f"No images for category={category!r}, part={part!r}")
        self.raw_dir = raw_dir
        self.size = size

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int) -> dict:
        row = self.table.iloc[index]
        mask_path = self.raw_dir / row["mask_path"] if row["mask_path"] else None
        return {
            "image": load_image(self.raw_dir / row["path"], self.size),
            "mask": load_mask(mask_path, self.size),
            "label": int(row["label"]),
            "path": row["path"],
        }
