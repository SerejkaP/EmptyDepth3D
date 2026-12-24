"""Reconstruct one 2:1 panorama using the thesis 'Ours' (OneFormer) settings."""

import argparse
from pathlib import Path

import torch
from emptydepth3d import EmptyDepth3D
from PIL import Image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panorama", type=Path)
    parser.add_argument("--weights", type=Path, required=True, help="Complete SceneDAP checkpoint")
    parser.add_argument("--output", type=Path, default=Path("scene.ply"))
    parser.add_argument(
        "--finite-scales", action="store_true",
        help="Repair nonpositive Gaussian widths at the poles during PLY export",
    )
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error(f"Missing checkpoint {args.weights}")
    if args.output.exists() or args.output.is_symlink():
        parser.error(f"Choose a new output path. {args.output} already exists.")
    if args.output.suffix.lower() != ".ply":
        parser.error("The output path must end in .ply")
    with Image.open(args.panorama) as image:
        if image.width != 2 * image.height:
            parser.error("Expected a 2:1 equirectangular panorama")
        pano = image.convert("RGB").resize((2048, 1024))
    if not torch.cuda.is_available():
        parser.error("This example requires a CUDA-capable GPU and CUDA-enabled PyTorch")

    model = EmptyDepth3D(
        device=torch.device("cuda"),
        dap_weights_path=str(args.weights),
        inpaint_bg=True,
        with_empty_depth=True,
        with_occlusion_segmentation=False,
        use_boundary_correction=False,
        use_bilateral_correction=False,
        dap_depth_scale=100,
        dap_num_passes=2,
    )
    scene = model.generate_world(pano_image=pano)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    scene.save(str(args.output), finite_scales=args.finite_scales)
    print(f"Saved {len(scene.centers):,} Gaussians to {args.output}")


if __name__ == "__main__":
    main()
