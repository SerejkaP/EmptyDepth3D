# Panorama-to-3D benchmark

[OB3D results](results/metrics_ob3d_raw.csv) · [2D-3D-Semantics results](results/metrics_2d3ds_raw.csv) · [Method](../method/) · [Reproducibility](../docs/verification.md#benchmark-and-data-checks)

Evaluate rendered RGB and depth from Gaussian PLY files. You can use your own reconstructions with `generate=false`. The original third-party generation scripts used on the compute cluster are unavailable. Their scores are retained as historical results.

## What the cameras measure

| Dataset | Sources | Views per reconstruction | Scope |
|:--|--:|:--|:--|
| [OB3D](https://github.com/gsisaoki/Omnidirectional_Blender_3D_Dataset) | 100 | 25 positions × 6 faces, including the source position | 4 Non-Egocentric scenes, 15,000 RGB views |
| [2D-3D-Semantics](https://github.com/alexsax/2D-3D-Semantics) | 137 | Perspective cameras at the source center | 6,992 RGB views across the [test split](splits/2d3ds/test.txt) |

OB3D evaluates `archiviz-flat`, `barbershop`, `classroom` and `sun-temple`. Both datasets report full-view metrics. The protocol has no separate mask for pixels revealed by translation. [Structured3D](https://structured3d-dataset.org/) supplies training data for SceneDAP.

## Install

Run from `benchmark/` in a Linux shell. A GPU and a compatible CUDA toolkit are needed for rendering. The metric stack can download CLIP ViT-B/32, AlexNet, Inception and BRISQUE assets on first use.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install "setuptools>=68,<81" wheel packaging ninja
python -m pip install torch==2.9.1 torchvision==0.24.1 \
  --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r eval_requirements.txt
python -m pip check
python evaluate.py --cfg job --resolve dataset=ob3d model=external generate=false generation_iters=1
```

The last command prints the resolved configuration without loading data or rendering any views. These dependencies are sufficient for evaluating existing files. For generation in this environment, also install PyTorch3D as in the [method guide](../method/README.md#installation), then run `python -m pip install -c ../method/constraints.txt ../method`. Alternatively, generate in the method environment with [the reconstruction example](../examples/reconstruct.py) and place the files as described below.

## Prepare the data

Obtain the original datasets separately. Provide roots containing `area_*/` for 2D-3D-Semantics and the scene folders with their supplied `test.txt` files for OB3D. Use a new output directory for each export.

```bash
python export_test.py --datasets 2d3ds ob3d \
  --path-2d3ds ../datasets/2D-3D-Semantics --path-ob3d ../datasets/OB3D \
  --splits-path splits --output-dir test
```

To prepare one dataset, supply only its name and corresponding path. Pass `--symlink` to link source files instead of copying them. The exporter also creates OB3D cube faces, face depths and camera JSON files. An existing prepared dataset can be selected with `dataset.path=/absolute/path/to/ob3d` or the corresponding `2d3ds` path.

```text
test/
  2d3ds/area_1/
    pano/{rgb,depth,pose}/
    data/{rgb,depth,pose}/
  ob3d/archiviz-flat/Non-Egocentric/
    test.txt
    images/  depths/  cameras/  data/
```

Check for missing files in the exporter log. [split_test.py](split_test.py) creates a custom 2D-3D-Semantics split in `splits_custom/`. Use `splits_path=splits_custom` only for a separate experiment.

## Evaluate precomputed PLY files

The evaluator looks under `<save_path>/<model.save_name or model.name>/<dataset>/`. For `model=external` the default directory is `external`. Example paths for the first source of each dataset follow.

```text
outputs/scenes/external/ob3d/archiviz-flat/Non-Egocentric/00002_render.ply
outputs/scenes/external/2d3ds/area_1/camera_08a99a5ae2894ef4b360c4e048320789_hallway_7_frame_equirectangular_domain_rgb_render.ply
```

Use a writable experiment directory. The evaluator appends to `metrics.log` and can retain renders alongside the PLY files. Keep the archived results in [results/](results/) separate.

```bash
python evaluate.py dataset=ob3d model=external generate=false \
  generation_iters=1 remove_generate=false remove_renders=false tensorboard.enabled=false
```

`generate=false` leaves input PLY files in place regardless of the cleanup flags. A limit of one selects one reconstruction with all its target views. Set `model.save_name=my_run` to select a different directory for the external preset.

[The PLY loader](utils/gsplat_utils.py) reads `x,y,z`, `f_dc_0..2`, logit `opacity`, log `scale_0..2` and quaternion `rot_0..3`. It uses the DC color coefficients. Named presets retain the original axis conventions for `dreamscene360`, `hunyuanworld_mirror`, `pano2room`, `worldgen` and `layerpano3d`. For a custom method configure `model.swap_yz`, `model.flip_xz` or `model.flip_xy` as needed. Generating another method under one of these names is disabled.

## Generate and evaluate EmptyDepth3D

Supply the [complete SceneDAP checkpoint](../method/README.md#weights). The first command only prints the resolved configuration. The second runs one reconstruction and its target views.

```bash
export EMPTYDEPTH3D_WEIGHTS="$PWD/../weights/best.pth"
python evaluate.py --cfg job --resolve dataset=ob3d model=emptydepth3d_with_seg generation_iters=1
python evaluate.py dataset=ob3d model=emptydepth3d_with_seg generate=true \
  generation_iters=1 remove_generate=false remove_renders=false tensorboard.enabled=false
```

For generation alone run `python generate.py dataset=ob3d model=emptydepth3d_with_seg generation_iters=1`. Its output can be evaluated with the same model name and `generate=false`. Use `dataset=2d3ds` for the other dataset.

**Check before a full run.** The [historical defaults](conf/config.yaml) are `dataset=2d3ds`, `model=without_empty_with_seg` and `generation_iters=-1`, which selects the full control experiment.

### Input checks and repeat runs

For a reproducibility run, add `strict_inputs=true` to the evaluation command. Before generation or metric initialization, the evaluator checks the selected source images, precomputed PLYs when applicable, reference depths, target images and camera metadata. A missing required file stops the run. One OB3D reconstruction still needs all target faces for its scene. For `generate.py`, the check covers only the source split and panoramas. These checks verify file presence and camera fields. They do not decode every image or PLY.

The default `strict_inputs=false` keeps the historical handling of missing files. The evaluator skips missing PLYs and OB3D targets without RGB. A missing OB3D pose uses identity rotation and zero translation. Check the warnings in `metrics.log` before comparing runs. The log reports processed sources, target cameras, scored RGB views and accepted depth views separately. A camera with undefined aligned RMSE still contributes to RGB metrics.

Both modes check planned output paths before processing the first source. Existing PLY outputs, renders and symlinks block reuse of those paths. Choose a fresh `save_path` for a new run. For evaluation of existing PLYs, keep the expected layout and pass `generate=false`.

The evaluator writes disposable outputs to a fresh temporary directory per source. To retain generated scenes and renders, set `remove_generate=false remove_renders=false`. The optional `dataset.restricted_data_path` file lists source RGB paths whose outputs are always retained. Generation alone keeps its PLY files.

### Presets and reported rows

All bundled generators resize the input to 2048 × 1024 and enable LaMa inpainting. The original PLY export is used throughout the benchmark.

| Row in the CSV files | Hydra model | Mask | Background depth |
|:--|:--|:--|:--|
| Ours | `emptydepth3d_with_seg` | OneFormer | EmptyDepth |
| Inpainting+depth | `without_empty_with_seg` | OneFormer | Depth after inpainting |
| Inpainting+depth+correction | `without_empty_boundary_bilateral_with_seg` | OneFormer | Same, with both corrections |
| Ours with occ_mask | `emptydepth3d` | SceneDAP | EmptyDepth |
| Inpainting+depth with occ_mask | `without_empty` | SceneDAP | Depth after inpainting |
| Inpainting+depth+correction with occ_mask | `without_empty_boundary_bilateral` | SceneDAP | Same, with both corrections |

`without_empty_boundary` enables boundary correction alone. It has no separate row in the two summary CSVs. The WG + DAP pass-count study and external baselines require the corresponding original outputs to evaluate.

## How to read the tables

- **RGB.** LPIPS, CLIP distance, PSNR, SSIM, NIQE and BRISQUE are aggregated across views for each reconstruction. [FID](utils/metrics.py) compares the sets of rendered and reference images for that reconstruction when at least two views are present. The reported FID is the mean of those values. Small sets of correlated views limit its interpretation.
- **Scale.** [evaluate.py](evaluate.py) estimates `s = median(predicted Z) / median(reference Z)` with separate validity masks on the source panorama. Both historical callers use the radial-to-cubemap Z factor `max(abs(dx), abs(dy), abs(dz))` on the reference panorama. On a [sample of 2D-3D-Semantics cameras](../docs/verification.md#dataset-checks), the observed depths were consistent with a radial panorama and perspective Z maps. The fallback is 1 when either mask has fewer than 1,000 valid pixels or estimation fails. `log_scale` is the mean absolute natural log of `s`.
- **Depth.** OB3D camera translations are multiplied by `s`. For aligned errors the rendered depth is divided by `s`. The original unaligned depth is scored separately when `s` differs from 1. 2D-3D-Semantics PNG depths use a factor of 1/512 and OB3D EXR depths use 1. RMSE is in the corresponding reference depth units. Abs Rel is dimensionless.
- **Coverage.** For a scored camera the numerator counts valid reference pixels with a valid prediction. The denominator counts valid reference pixels. Validity uses open intervals starting at zero. OB3D upper limits are 20, 10, 15 and 20 for Archiviz Flat, Barbershop, Classroom and Sun Temple. The 2D-3D-Semantics camera limit is 100 and the source alignment limit is 50. [Depth scoring](utils/metrics_computer.py) omits cameras with undefined aligned RMSE from the depth averages, including coverage. For the original OB3D **Ours** run this gave 14,955 depth views out of 15,000 RGB views.
- **Averages.** View scores are averaged within each reconstruction, then across reconstructions. Each of the four OB3D scenes contributes 25 sources. Averages of the four rounded scene tables can differ in the last decimal from the unrounded log. The original CSV and Markdown files are preserved.
- **Time.** The [generation timer](utils/emptydepth3d.py) brackets `generate_world`. It excludes model construction and saving and has no explicit CUDA synchronization. Treat the historical times as indicative. See [verification notes](../docs/verification.md) for the timing discrepancy in the occlusion-head row.
