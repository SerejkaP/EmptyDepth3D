# EmptyDepth3D: Geometry-Guided 3D Scene Reconstruction from a Single Panorama

**Sergei Pisarenko** · HSE University · 2026

EmptyDepth3D reconstructs a 3D Gaussian scene from one indoor panorama. It predicts the depth of the **empty room** to place surfaces that become visible when the camera moves past furniture.

[![Quick start](assets/buttons/quick-start.svg)](#quick-start) [![Download weights on Hugging Face](assets/buttons/weights.svg)](https://huggingface.co/SerejkaP/EmptyDepth3D) [![Method](assets/buttons/method.svg)](method/) [![Results](assets/buttons/results.svg)](#results) [![Benchmark](assets/buttons/benchmark.svg)](benchmark/)

<table>
  <tr>
    <th width="50%">Inpainting + depth</th>
    <th width="50%">EmptyDepth3D</th>
  </tr>
  <tr>
    <td colspan="2"><img src="assets/archiviz-flat.gif" width="100%" alt="Synchronized camera motion. Larger gaps appear along the floor and doorway on the left."></td>
  </tr>
</table>

*Same source panorama, OneFormer mask and camera path. Watch the floor on the right and the edge of the doorway. EmptyDepth3D fills more of both areas, though streaks remain along the partition.* [Scene and credits](assets/README.md)

## Where should a hidden surface go?

A chair hides both the appearance of the wall behind it and its distance from the camera. Inpainting supplies color. **EmptyDepth**, the learned part of this method, estimates where the wall would be if the room were empty.

| Input panorama | Predicted empty-room depth |
|:---:|:---:|
| [![Furnished OB3D apartment](assets/archiviz-flat-00002.png)](assets/archiviz-flat-00002.png) | [![Full empty-room distance map, dark near and bright far](assets/empty-depth.png)](assets/empty-depth.png) |

The map shows the full prediction before masking. Brighter colors indicate larger distances within this panorama. The far window remains visible in the depth map while much of the furniture disappears.

### How it works

1. **Read the furnished scene.** [SceneDAP](method/src/dap/scene_dap.py) extends DAP with heads for occlusion, boundaries and visibility. The [empty-depth adapter](method/src/dap/scene_dap.py#L59-L118) combines their predictions with image features and furnished depth. It learns from paired furnished and empty panoramas in Structured3D.
2. **Build a background layer.** The [reconstruction pipeline](method/src/emptydepth3d/emptydepth3d.py) aligns the two depth maps. It selects foreground regions and uncertain depth edges, fills their colors with LaMa and rejects background samples in front of observed geometry.
3. **Merge two sets of Gaussians.** Back-project the observed panorama and the recovered background into a shared 3D frame. Save the result as a single PLY file.

The main configuration uses OneFormer for the fill mask. The adapter still receives the SceneDAP head predictions. The [lighter variant](benchmark/conf/model/emptydepth3d.yaml) reuses the occlusion head for masking. [See the architecture diagram](method/README.md#architecture).

## Results

**OB3D** tests camera translation. For the same segmentation and inpainting setup, EmptyDepth3D reduced mean scale-aligned depth RMSE by **5.8%** and increased coverage by **1.16 percentage points** across four scenes. The largest depth improvement came from [Sun Temple](benchmark/results/metrics_ob3d_sun_temple.csv). On [Archiviz Flat](benchmark/results/metrics_ob3d_archiviz_flat.csv), coverage improved while aligned RMSE rose slightly.

| Dataset | Background geometry | LPIPS ↓ | PSNR ↑ | SSIM ↑ | Aligned RMSE ↓ | Coverage ↑ |
|:--|:--|--:|--:|--:|--:|--:|
| OB3D | Inpainting + depth | 0.4620 | 17.0621 | 0.4727 | 0.6570 | 95.82% |
| OB3D | **EmptyDepth3D** | **0.4584** | **17.3089** | **0.4809** | **0.6187** | **96.98%** |
| 2D-3D-Semantics | Inpainting + depth | 0.2297 | **25.9963** | 0.9455 | 0.9018 | 99.99% |
| 2D-3D-Semantics | **EmptyDepth3D** | **0.2291** | 25.9944 | **0.9475** | **0.8918** | **100.00%** |

**2D-3D-Semantics** uses perspective views at the original camera center. The differences here are small. Both protocols score full views, so neither isolates the accuracy of newly revealed surfaces.

These are the original thesis results. See all 16 configurations, including the occlusion-head variants, raw depth errors, FID and timings in the [OB3D CSV](benchmark/results/metrics_ob3d_raw.csv) and [2D-3D-Semantics CSV](benchmark/results/metrics_2d3ds_raw.csv). The [protocol](benchmark/README.md#how-to-read-the-tables) explains masks, scale and averaging.

## Quick start

[Install the method](method/README.md#installation) on Linux with Python 3.11 and CUDA. From the repository root, prepare the [SceneDAP weights](method/README.md#weights) and reconstruct the example. If you already have the weights, follow the [offline instructions](method/README.md#offline-setup).

```bash
python scripts/download_weights.py
python examples/reconstruct.py assets/archiviz-flat-00002.png \
  --weights weights/best.pth --output outputs/room.ply --finite-scales
```

Open the PLY with a 3D Gaussian Splatting viewer. The example uses the **Ours** configuration. Pass your own 2:1 equirectangular panorama in place of the example image.

The optional `--finite-scales` flag repairs nonpositive Gaussian widths at the poles when writing the file. Omit it for the [original thesis export](method/README.md#ply-export). The benchmark uses the historical export.

## Reproducing the study

- [Reconstruct one panorama](method/README.md) with the Python API, inspect empty-room depth or select a control.
- [Run the benchmark](benchmark/README.md) with generated or precomputed PLY files. Its evaluation environment works independently of the method.
- [Review training settings](method/README.md#training-on-structured3d) and [reproducibility checks](docs/verification.md).

## Limitations

- Hidden geometry is inferred from a single observation. Large translations can reveal holes, stretched textures and repeated edges.
- The evaluation uses reference depth to align scale. Absolute metric accuracy and aligned reconstruction accuracy are separate questions.
- The adapter was trained and run with different depth normalization settings. The [training notes](method/README.md#training-on-structured3d) document both values and the untested smoothness weighting.

## Citation and acknowledgements

If you use this implementation, please cite the project and the datasets and models you use.

```bibtex
@misc{pisarenko2026emptydepth3d,
  author = {Pisarenko, Sergei},
  title  = {{EmptyDepth3D}: Geometry-Guided 3D Scene Reconstruction from a Single Panorama},
  year   = {2026},
  url    = {https://github.com/SerejkaP/EmptyDepth3D},
  note   = {Master's thesis project, HSE University}
}
```

This project builds on [WorldGen](https://github.com/ZiYang-xie/WorldGen), [DAP](https://github.com/Insta360-Research-Team/DAP), [DINOv3](https://github.com/facebookresearch/dinov3), [OneFormer](https://github.com/SHI-Labs/OneFormer) and [LaMa](https://github.com/advimman/lama). We acknowledge the use of Meta's DINOv3 materials. See [third-party notices](THIRD_PARTY_NOTICES.md) for the separate terms covering code, models and visuals.
