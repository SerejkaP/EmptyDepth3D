# Based on WorldGen https://github.com/ZiYang-xie/WorldGen
# Author: Ziyang Xie
# taken from https://github.com/ZiYang-xie/WorldGen/blob/main/src/worldgen/models/inpaint_model.py
import hashlib
import os
from contextlib import contextmanager
from urllib.parse import urlparse

import numpy as np
import torch

LAMA_MODEL_URL = os.environ.get(
    "LAMA_MODEL_URL",
    "https://github.com/Sanster/models/releases/download/add_big_lama/big-lama.pt",
)
LAMA_SHA256 = "344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9"


def _get_cache_path(url: str) -> str:
    hub_dir = torch.hub.get_dir()
    model_dir = os.path.join(hub_dir, "checkpoints")
    os.makedirs(model_dir, exist_ok=True)
    filename = os.path.basename(urlparse(url).path)
    return os.path.join(model_dir, filename)


@contextmanager
def _verified_model(url: str):
    """Verify the same open file passed to the TorchScript loader."""
    cached = _get_cache_path(url)
    if not os.path.lexists(cached):
        torch.hub.download_url_to_file(url, cached, hash_prefix=LAMA_SHA256, progress=True)
    with open(cached, "rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
        if digest != LAMA_SHA256:
            raise ValueError(
                f"Big LaMa SHA-256 mismatch for {cached}. Expected {LAMA_SHA256}, "
                f"got {digest}. Move the file aside and retry with the official weights."
            )
        weights.seek(0)
        yield weights


def _norm_img(np_img: np.ndarray) -> np.ndarray:
    if np_img.ndim == 2:
        np_img = np_img[:, :, np.newaxis]
    return np.transpose(np_img, (2, 0, 1)).astype("float32") / 255


class LaMa:
    @staticmethod
    def download():
        with _verified_model(LAMA_MODEL_URL):
            pass

    def init_model(self, device, **kwargs):
        with _verified_model(LAMA_MODEL_URL) as weights:
            self.model = torch.jit.load(weights, map_location="cpu").to(device).eval()

    def __init__(self, device: torch.device = 'cuda'):
        self.device = device
        self.init_model(device)

    @staticmethod
    def is_downloaded() -> bool:
        return os.path.exists(_get_cache_path(LAMA_MODEL_URL))

    def infer(self, image, mask):
        """Input image and output image have same size
        image: [H, W, C] RGB
        mask: [H, W]
        return: BGR IMAGE
        """
        image = _norm_img(image)
        mask = _norm_img(mask)

        mask = (mask > 0) * 1
        image = torch.from_numpy(image).unsqueeze(0).to(self.device)
        mask = torch.from_numpy(mask).unsqueeze(0).to(self.device)

        inpainted_image = self.model(image, mask)

        cur_res = inpainted_image[0].permute(1, 2, 0).detach().cpu().numpy()
        cur_res = np.clip(cur_res * 255, 0, 255).astype("uint8")
        return cur_res
