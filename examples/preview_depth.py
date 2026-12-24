"""Plot the full empty-room distance prediction before the fill mask is applied."""

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from emptydepth3d.pano_depth import build_dap_depth_model, pred_pano_depth_dap


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panorama", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("empty-depth.png"))
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix.lower() != ".png":
        parser.error("Choose a new .png output path")
    with Image.open(args.panorama) as image:
        if image.width != 2 * image.height:
            parser.error("Expected a 2:1 equirectangular panorama")
        pano = image.convert("RGB").resize((2048, 1024))

    model = build_dap_depth_model(str(args.weights))
    # Match the precision used by the OneFormer reconstruction preset.
    torch.set_float32_matmul_precision("high")
    predictions = pred_pano_depth_dap(model, pano, depth_scale=100, num_passes=2)
    depth = predictions["depth_empty"].cpu().numpy()
    if not np.isfinite(depth).all() or depth.max() <= depth.min():
        raise ValueError("Expected a finite, nonconstant empty-room prediction")

    # This color mapping affects the visualization only. Brighter pixels are farther.
    relative = (depth - depth.min()) / (depth.max() - depth.min())
    heatmap = cv2.applyColorMap(np.rint(255 * relative).astype(np.uint8), cv2.COLORMAP_MAGMA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), heatmap):
        raise OSError(f"Could not write {args.output}")


if __name__ == "__main__":
    main()
