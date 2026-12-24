# EmptyDepth3D method

[Overview and comparisons](../README.md) · [SceneDAP](src/dap/scene_dap.py) · [Reconstruction](src/emptydepth3d/emptydepth3d.py) · [Benchmark presets](../benchmark/conf/model/)

The input is one 2:1 equirectangular RGB panorama. The output is a set of 3D Gaussians with positions, colors, opacities, rotations and scales. You can reconstruct the supplied example without installing the evaluation stack.

## Architecture

**EmptyDepth predicts the geometry behind furniture.** In the depth map on the left, the sofa and chairs hide part of the floor. In the empty-room prediction at the center, the floor continues behind them.

<p align="center">
  <a href="../assets/emptydepth3d-pipeline.png"><img src="../assets/emptydepth3d-pipeline.png" width="100%" alt="The input panorama and furnished depth form the base scene. Empty-room depth, the fill mask and inpainted colors form a second Gaussian layer. Merging both layers produces the final 3D scene."></a>
</p>

*EmptyDepth3D reconstruction pipeline, thesis Figure 4.1.* [Full resolution](../assets/emptydepth3d-pipeline.png) · [Scene credits](../assets/README.md#apartment-example)

The [main preset](../benchmark/conf/model/emptydepth3d_with_seg.yaml) predicts both depth maps from the original RGB panorama. OneFormer selects foreground objects, and the fill mask also includes uncertain depth edges. LaMa supplies the missing colors. The [reconstruction pipeline](src/emptydepth3d/emptydepth3d.py) aligns the depth scales, discards background samples in front of visible surfaces and merges the two sets of Gaussians.

### SceneDAP and the EmptyDepth adapter

[SceneDAP](src/dap/scene_dap.py) shares DINOv3 features across the DAP depth head and three auxiliary heads. The dotted arrows show the four maps that the [EmptyDepth adapter](src/dap/scene_dap.py#L59-L118) combines with its features. They encode furnished depth, occlusions, object boundaries and confidence in each depth estimate (*Veracity* in the diagram, `pred_vis` in the code).

<p align="center">
  <a href="../assets/scenedap-heads.svg"><img src="../assets/scenedap-heads.svg" width="100%" alt="Shared features feed the depth, occlusion, boundary and veracity heads and the adapter. The Empty Depth head uses all four maps and the adapter features to predict empty-room depth."></a>
</p>

*SceneDAP prediction heads, adapted from thesis Figure 4.3.* [SVG](../assets/scenedap-heads.svg) · [draw.io source](../assets/scenedap-heads.drawio)

The adapter receives all four maps even when OneFormer supplies the segmentation. The [occlusion-head variant](../benchmark/conf/model/emptydepth3d.yaml) also uses SceneDAP for masking. The [inpainting control](../benchmark/conf/model/without_empty_with_seg.yaml) estimates background depth by running the depth model again on the filled RGB image.

## Installation

Run from the **repository root** in a Linux shell. The [tested setup](../docs/verification.md) uses Python 3.11 and a CUDA GPU. PyTorch3D provides `matrix_to_quaternion`. Install a matching wheel if you have one. Building the pinned source below requires Git, a C++ compiler and a compatible CUDA toolkit.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "setuptools>=68,<81" wheel ninja packaging iopath
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation \
  "git+https://github.com/facebookresearch/pytorch3d.git@cbcae096a0b9b04f7c515d11bb4285a82e96b8d7"
python -m pip install -c method/constraints.txt ./method
python -m pip check
```

The [constraints](constraints.txt) describe a reference stack. Other GPUs may need a different PyTorch, torchvision and PyTorch3D combination. Keep these packages compatible with each other. The reconstruction path ran without xFormers. Optional DINOv2 imports can still print `xFormers not available`.

## Weights

Run the [download script](../scripts/download_weights.py) from the repository root to fetch the weights from [SerejkaP/EmptyDepth3D](https://huggingface.co/SerejkaP/EmptyDepth3D). For private access, run `hf auth login` in the same environment with an account that has read access to the model. For a local copy, use the [offline commands](#offline-setup).

```bash
python scripts/download_weights.py
```

The default download pairs **EmptyDepth3D's three prediction heads and empty-room adapter** (495 MB) with [DAP `model.pth`](https://huggingface.co/Insta360-Research/DAP-weights/tree/841dee1c335dd1b835903cfd2051cdcf3262eeda) (1.46 GB). If you already have the original DAP file, use `--dap /path/to/model.pth` to download only the trained components. Without a cache, the two downloads total about 1.96 GB.

For a single-file backup, use the following command **instead**. It retrieves `full/emptydepth3d-full.pth` directly without contacting the DAP repository.

```bash
python scripts/download_weights.py --full
```

Either route writes all 1,114 SceneDAP tensors to `weights/best.pth`. The script checks [SHA-256 hashes](../docs/verification.md#model-provenance) before loading or copying the weights and refuses to replace existing files. Use `--output PATH` for a different destination. The reconstruction loader uses `weights_only=True` on CPU and requires an exact match to the model. It also accepts the historical training wrapper with a `model` key.

The main reconstruction preset also needs [OneFormer](https://huggingface.co/shi-labs/oneformer_ade20k_swin_large) and its processor files from Hugging Face, plus [Big LaMa](https://github.com/Sanster/models/releases/tag/add_big_lama) from Torch Hub. The first reconstruction downloads missing assets. Before loading TorchScript, the LaMa loader checks the [expected SHA-256](../docs/verification.md#model-provenance) even for cached files. If a cached file fails verification, move it aside and retry. A mirror set through `LAMA_MODEL_URL` must serve identical bytes. See [model terms](../THIRD_PARTY_NOTICES.md#separately-obtained-models).

### Offline setup

With a local copy of the model folder, choose one command. The first reads `emptydepth3d-heads.pth` from the folder and takes a separate DAP file. The second reads its `full/` subdirectory. To run the main preset offline, cache OneFormer and Big LaMa beforehand.

```bash
python scripts/download_weights.py --local-dir /path/to/model-folder --dap /path/to/model.pth
# Or use the full SceneDAP backup
python scripts/download_weights.py --local-dir /path/to/model-folder --full
```

## Reconstruct a scene

```bash
python examples/reconstruct.py assets/archiviz-flat-00002.png \
  --weights weights/best.pth --output outputs/room.ply --finite-scales
```

The same settings in Python correspond to `model=emptydepth3d_with_seg` in the benchmark.

```python
from PIL import Image
from emptydepth3d import EmptyDepth3D

pano = Image.open("assets/archiviz-flat-00002.png").convert("RGB").resize((2048, 1024))
model = EmptyDepth3D(
    dap_weights_path="weights/best.pth",
    inpaint_bg=True,
    with_empty_depth=True,
    with_occlusion_segmentation=False,
    use_boundary_correction=False,
    use_bilateral_correction=False,
    dap_depth_scale=100,
    dap_num_passes=2,
)
scene = model.generate_world(pano)
scene.save("room.ply", finite_scales=True)
```

| Setting | Constructor default | Thesis **Ours** | **Ours with occ_mask** | **Inpainting+depth** |
|:--|:--:|:--:|:--:|:--:|
| `inpaint_bg` | False | True | True | True |
| `with_empty_depth` | True | True | True | False |
| `with_occlusion_segmentation` | True | False | True | False |
| `use_boundary_correction` | True | False | False | False |
| `use_bilateral_correction` | False | False | False | False |

`with_occlusion_segmentation=True` selects the learned DAP mask. Setting it to `False` selects OneFormer. The two depth passes use the original panorama and a half-width cyclic shift. Blending reduces seam artifacts. The depth scale of 100 is an inference parameter and does not guarantee metric scale.

### PLY export

Choose a new filename for each export. Both modes refuse to replace a file or symlink.

- `scene.save("scene.ply")` preserves the historical behavior used for all reported numbers. Its polar angle grid includes both endpoints. At these rows, the longitudinal width can be zero or slightly negative and the logarithm can produce −∞ or NaN.
- `scene.save("scene-finite.ply", finite_scales=True)` recomputes only nonpositive horizontal widths at export. For a 2:1 image the angular steps match, so the corrected width is the vertical width multiplied by `hypot(x, z) / norm(x, y, z)` along the pixel-center ray. The in-memory scene remains unchanged. Irrecoverable input scales raise an error.

Use the second option for viewers that require finite values. The [single-panorama comparison](../docs/verification.md) checks both files. No benchmark score is attributed to the optional export.

### Inspect the geometric prediction

```bash
python examples/preview_depth.py assets/archiviz-flat-00002.png \
  --weights weights/best.pth --output outputs/empty-depth.png
```

This plots the full estimate before filling or discarding background pixels. The color range runs from the minimum to the maximum predicted distance in that panorama. The PNG is for visualization only.

## Training on Structured3D

The training code is included for inspecting the original procedure. It requires the [Structured3D data](https://structured3d-dataset.org/) and the [original base DAP weights](https://huggingface.co/Insta360-Research/DAP-weights/tree/841dee1c335dd1b835903cfd2051cdcf3262eeda). The example commands assume `datasets/Structured3D` and `weights/model.pth`. Download access, dataset terms and the base model are separate from reconstruction.

1. [Stage one](src/dap/structured3d_train/train_heads.py) freezes the pretrained model and learns occlusion, boundary and visibility heads. The adapter training run used the final stage-one checkpoint at epoch 10.
2. [Stage two](src/dap/structured3d_train/train_adapter.py) initializes the adapter neck from the depth head and trains only `empty_adapter`. The saved reference used 30 epochs. The script default remains 10, so the command sets 30 explicitly. Both stages reserve the last 300 sorted scenes for validation by default.

```bash
python -m pip install -c method/constraints.txt "./method[train]"
python method/src/dap/structured3d_train/train_heads.py \
  --data_root datasets/Structured3D --weights weights/model.pth \
  --out_dir checkpoints/scene_dap --epochs 10
python method/src/dap/structured3d_train/train_adapter.py \
  --data_root datasets/Structured3D --weights checkpoints/scene_dap/last.pth \
  --out_dir checkpoints/scene_dap_adapter --epochs 30
```

The adapter loss combines SiLog, L1 and 0.1 times a smoothness term. Spatial differences in **empty-scene depth** receive weights `exp(−10 × predicted_occlusion)`. This weakens regularization behind foreground objects, including potentially smooth hidden walls. The study did not isolate the effect of this weighting.

The adapter uses `max_depth=10` during training and `max_depth=1` during reconstruction. This value also normalizes an input channel to the adapter. In a [single-panorama check](../docs/verification.md#adapter-depth-scale), the two settings produced different empty-scene depths after median alignment. The reason for the original choice and its effect on benchmark accuracy remain unknown. Both settings are preserved.

## License

See the [method license](LICENSE) and [third-party notices](../THIRD_PARTY_NOTICES.md) for the bundled components and separately obtained models.
