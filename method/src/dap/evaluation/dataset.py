import os
import sys
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_EVAL_DIR)
_TRAIN_DIR = os.path.join(_ROOT_DIR, "structured3d_train")
sys.path.insert(0, _TRAIN_DIR)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _normalize_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    return (rgb_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD


# ──────────────────────────── Indoor360 ────────────────────────────

class Indoor360AdapterDataset(Dataset):
    """Датасет Indoor360 для оценки empty_adapter.

    Формат test.txt: одна строка = один ID (e.g. 3FO4IP7WFNBR_2134).
    image/{ID}_full.jpg  — RGB с мебелью (вход модели)
    depth/{ID}_full_depth.png  — глубина с мебелью, int32 мм
    depth/{ID}_empty_depth.png — глубина пустой сцены, int32 мм

    Возвращает (rgb_t, depth_full_t, depth_empty_t).
    """

    def __init__(self, root: str, test_file: str):
        self.root = root
        self.samples: list[str] = []
        with open(test_file) as f:
            for line in f:
                sid = line.strip()
                if sid:
                    self.samples.append(sid)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sid = self.samples[idx]

        rgb_path = os.path.join(self.root, "image", f"{sid}_full.jpg")
        full_depth_path = os.path.join(self.root, "depth", f"{sid}_full_depth.png")
        empty_depth_path = os.path.join(self.root, "depth", f"{sid}_empty_depth.png")

        rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.uint8)
        rgb_t = torch.from_numpy(_normalize_rgb(rgb).transpose(2, 0, 1))

        depth_full = np.array(Image.open(full_depth_path), dtype=np.int32).astype(np.float32) / 1000.0
        depth_full_t = torch.from_numpy(depth_full).unsqueeze(0)

        depth_empty = np.array(Image.open(empty_depth_path), dtype=np.int32).astype(np.float32) / 1000.0
        depth_empty_t = torch.from_numpy(depth_empty).unsqueeze(0)

        return rgb_t, depth_full_t, depth_empty_t