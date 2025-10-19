from __future__ import annotations
import os, warnings
from pathlib import Path
from typing import List, Tuple, Union, Optional
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def _read_lines(p: Union[str, Path]) -> List[str]:
    p = Path(p)
    if not p.exists():
        raise FileNotFoundError(f"List file not found: {p}")
    return [ln.strip() for ln in p.read_text().splitlines() if ln.strip()]

def _load_classes(p: Optional[Union[str, Path]]) -> List[str]:
    if p is None: return []
    p = Path(p)
    if not p.exists(): return []
    return [c.strip() for c in p.read_text().splitlines() if c.strip()]

def _canon_path(root: Path, rel: str, search_subdirs=("Train","Test")) -> Path:
    cand = root / rel
    if cand.exists(): return cand
    for sd in search_subdirs:
        cand = root / sd / rel
        if cand.exists(): return cand
    # try basename under Train/Test
    b = os.path.basename(rel)
    for sd in search_subdirs:
        cand = root / sd / b
        if cand.exists(): return cand
    return root / rel  # may not exist; filtered below

class ListDataset(Dataset):
    """
    Lines can be either:
      'relative/or/filename.jpg <label_id>'
      'relative/or/filename.jpg'            (label=-1)
    """
    def __init__(self, root, list_file, classes_txt: Optional[Union[str, Path]] = None, transform=None):
        self.root = Path(root)
        self.transform = transform
        self.classes = _load_classes(classes_txt)

        samples: List[Tuple[Path, int]] = []
        for ln in _read_lines(list_file):
            parts = ln.split()
            if len(parts) == 1:
                rel, y = parts[0], -1
            else:
                rel, y = " ".join(parts[:-1]), int(parts[-1])
            samples.append((_canon_path(self.root, rel), y))

        missing = [str(p) for p, _ in samples if not p.exists()]
        if missing:
            warnings.warn(f"[ListDataset] Missing {len(missing)} files; first few: {missing[:3]}")
            samples = [(p, y) for p, y in samples if p.exists()]

        self.samples = samples

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        p, y = self.samples[idx]
        img = Image.open(p).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, (int(y) if y is not None else -1)
