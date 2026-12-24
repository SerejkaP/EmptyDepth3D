import numpy as np
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
from torchvision import transforms
import os
from gt_masks import make_occ, make_bnd, make_vis

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _load_rgb_raw(path: str) -> np.ndarray:
    return np.array(Image.open(path))[:, :, :3]


def _normalize_rgb(rgb_uint8: np.ndarray) -> np.ndarray:
    return (rgb_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD


def _load_depth_mm(path: str) -> np.ndarray:
    return np.array(Image.open(path), dtype=np.uint16).astype(np.float32)


def _load_depth_meters(path: str) -> np.ndarray:
    return _load_depth_mm(path) / 1000.0


def _load_normals(path: str) -> np.ndarray:
    px = np.array(Image.open(path))[:, :, :3].astype(np.float32)
    n = px / 128.0 - 1.0
    norm = np.linalg.norm(n, axis=2, keepdims=True).clip(min=1e-6)
    return (n / norm).transpose(2, 0, 1).astype(np.float32)


def _make_color_aug():
    try:
        return transforms.ColorJitter(
            brightness=(0.8, 1.2),
            contrast=(0.8, 1.2),
            saturation=(0.8, 1.2),
            hue=(-0.1, 0.1),
        )
    except TypeError:
        return transforms.ColorJitter(
            brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1
        )


class Structured3DPanoDataset(Dataset):
    """Датасет для обучения голов occ/bnd/vis (train_heads.py)."""

    def __init__(
        self,
        root: str,
        scene_ids: list[str],
        furnishing: str = "full",
        is_training: bool = False,
        color_augmentation: bool = True,
        LR_flip_augmentation: bool = True,
        yaw_rotation_augmentation: bool = True,
    ):
        self.is_training = is_training
        self.color_augmentation = color_augmentation and is_training
        self.LR_flip_augmentation = LR_flip_augmentation and is_training
        self.yaw_rotation_augmentation = yaw_rotation_augmentation and is_training

        if self.color_augmentation:
            self.color_aug = _make_color_aug()

        self.samples: list[str] = []
        for sid in scene_ids:
            rendering = os.path.join(root, sid, "2D_rendering")
            if not os.path.isdir(rendering):
                continue
            for room in sorted(os.listdir(rendering)):
                pano_dir = os.path.join(rendering, room, "panorama", furnishing)
                if (
                    os.path.isfile(os.path.join(pano_dir, "rgb_rawlight.png"))
                    and os.path.isfile(os.path.join(pano_dir, "depth.png"))
                    and os.path.isfile(os.path.join(pano_dir, "semantic.png"))
                ):
                    self.samples.append(pano_dir)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        pano_dir = self.samples[idx]

        rgb_raw = _load_rgb_raw(os.path.join(pano_dir, "rgb_rawlight.png"))
        depth_mm = _load_depth_mm(os.path.join(pano_dir, "depth.png"))  # (H, W)
        semantic = np.array(Image.open(os.path.join(pano_dir, "semantic.png")))

        w = rgb_raw.shape[1]

        if self.yaw_rotation_augmentation:
            roll = random.randint(0, w)
            rgb_raw = np.roll(rgb_raw, roll, axis=1)
            depth_mm = np.roll(depth_mm, roll, axis=1)
            semantic = np.roll(semantic, roll, axis=1)

        if self.LR_flip_augmentation and random.random() > 0.5:
            rgb_raw = rgb_raw[:, ::-1, :].copy()
            depth_mm = depth_mm[:, ::-1].copy()
            semantic = semantic[:, ::-1].copy()

        if self.color_augmentation and random.random() > 0.5:
            rgb_raw = np.asarray(self.color_aug(transforms.ToPILImage()(rgb_raw)))

        rgb_t = torch.from_numpy(_normalize_rgb(rgb_raw).transpose(2, 0, 1))

        bnd = make_bnd(semantic, depth_mm)
        occ_t = torch.from_numpy(make_occ(semantic)).unsqueeze(0)
        bnd_t = torch.from_numpy(bnd).unsqueeze(0)
        vis_t = torch.from_numpy(make_vis(depth_mm, semantic, bnd)).unsqueeze(0)

        return rgb_t, occ_t, bnd_t, vis_t


class Structured3DAdapterDataset(Dataset):
    """Датасет для обучения empty_adapter (adapter_train.py)"""

    def __init__(
        self,
        root: str,
        scene_ids: list[str],
        furnishing: str = "full",
        use_normals: bool = False,
        is_training: bool = False,
        color_augmentation: bool = True,
        LR_flip_augmentation: bool = True,
        yaw_rotation_augmentation: bool = True,
    ):
        self.use_normals = use_normals
        self.is_training = is_training
        self.color_augmentation = color_augmentation and is_training
        self.LR_flip_augmentation = LR_flip_augmentation and is_training
        self.yaw_rotation_augmentation = yaw_rotation_augmentation and is_training

        if self.color_augmentation:
            self.color_aug = _make_color_aug()

        self.samples: list[tuple[str, str]] = []  # (pano_dir, empty_dir)

        for sid in scene_ids:
            rendering = os.path.join(root, sid, "2D_rendering")
            if not os.path.isdir(rendering):
                continue
            for room in sorted(os.listdir(rendering)):
                pano_dir = os.path.join(rendering, room, "panorama", furnishing)
                empty_dir = os.path.join(rendering, room, "panorama", "empty")

                has_base = (
                    os.path.isfile(os.path.join(pano_dir, "rgb_rawlight.png"))
                    and os.path.isfile(os.path.join(pano_dir, "depth.png"))
                    and os.path.isfile(os.path.join(pano_dir, "semantic.png"))
                    and os.path.isfile(os.path.join(empty_dir, "depth.png"))
                )
                if not has_base:
                    continue

                if use_normals and not os.path.isfile(
                    os.path.join(pano_dir, "normal.png")
                ):
                    continue

                self.samples.append((pano_dir, empty_dir))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        pano_dir, empty_dir = self.samples[idx]

        rgb_raw = _load_rgb_raw(os.path.join(pano_dir, "rgb_rawlight.png"))
        depth_mm = _load_depth_mm(os.path.join(pano_dir, "depth.png"))
        semantic = np.array(Image.open(os.path.join(pano_dir, "semantic.png")))
        depth_empty_mm = _load_depth_mm(os.path.join(empty_dir, "depth.png"))

        if self.use_normals:
            normals = _load_normals(os.path.join(pano_dir, "normal.png"))
        else:
            h, w = depth_mm.shape
            normals = np.zeros((3, h, w), dtype=np.float32)

        w = rgb_raw.shape[1]

        if self.yaw_rotation_augmentation:
            roll = random.randint(0, w)
            rgb_raw = np.roll(rgb_raw, roll, axis=1)
            depth_mm = np.roll(depth_mm, roll, axis=1)
            semantic = np.roll(semantic, roll, axis=1)
            depth_empty_mm = np.roll(depth_empty_mm, roll, axis=1)
            normals = np.roll(normals, roll, axis=2)

        if self.LR_flip_augmentation and random.random() > 0.5:
            rgb_raw = rgb_raw[:, ::-1, :].copy()
            depth_mm = depth_mm[:, ::-1].copy()
            semantic = semantic[:, ::-1].copy()
            depth_empty_mm = depth_empty_mm[:, ::-1].copy()
            normals = normals[:, :, ::-1].copy()
            normals[0] = -normals[0]

        if self.color_augmentation and random.random() > 0.5:
            rgb_raw = np.asarray(self.color_aug(transforms.ToPILImage()(rgb_raw)))

        rgb_t = torch.from_numpy(_normalize_rgb(rgb_raw).transpose(2, 0, 1))

        bnd = make_bnd(semantic, depth_mm)
        occ_t = torch.from_numpy(make_occ(semantic)).unsqueeze(0)
        bnd_t = torch.from_numpy(bnd).unsqueeze(0)
        vis_t = torch.from_numpy(make_vis(depth_mm, semantic, bnd)).unsqueeze(0)

        depth_empty = depth_empty_mm / 1000.0
        depth_empty_t = torch.from_numpy(depth_empty).unsqueeze(0)
        # empty_conf_t = (depth_empty_t > 0).float()
        normals_t = torch.from_numpy(normals)

        return rgb_t, occ_t, bnd_t, vis_t, depth_empty_t, normals_t
