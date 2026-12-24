import time

import torch
from emptydepth3d import EmptyDepth3D
from PIL import Image

from .outputs import check_outputs


def emptydepth3d_generate(pano_path: str, save_path: str, **model_params) -> float:
    check_outputs([save_path])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pano_image = Image.open(pano_path).convert("RGB").resize((2048, 1024))
    ed3d = EmptyDepth3D(
        inpaint_bg=True,
        device=device,
        **model_params,
    )
    start_time = time.time()
    splat = ed3d.generate_world(pano_image=pano_image)
    end_time = time.time()
    print(f"Saving rendered GS {save_path}")
    splat.save(save_path)
    print("Saving successfully!!!")
    return end_time - start_time
