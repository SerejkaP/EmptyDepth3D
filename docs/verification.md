# Reproducibility checks

## One reconstruction

An isolated Linux environment under WSL installed the method from a wheel built from this project. Both `emptydepth3d` and `dap` resolved inside that environment. The test ran offline on a GeForce RTX 5070 Ti with 16 GB of VRAM, Python 3.11, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128 and PyTorch3D 0.7.9. xFormers was absent. Dependencies and pretrained models came from local caches. The test used a cached PyTorch3D wheel. The pinned source revisions and PyTorch wheel listings were accessible. Installation from a completely empty cache and a fresh PyTorch3D source build remain unverified.

The [input](../assets/archiviz-flat-00002.png) was OB3D `archiviz-flat/Non-Egocentric/00002`. The [example](../examples/reconstruct.py) loaded all 1,114 SceneDAP state entries strictly and used the OneFormer preset. The [checkpoint hashes](#model-provenance) identify the tested files.

| Check | Observation |
|:--|:--|
| Historical export | Byte-identical to the archived PLY for this source |
| PLY size | 185,714,401 bytes, 2,731,088 Gaussians, 17 fields |
| Historical `scale_0` | 2,111 NaNs and 2,048 negative infinities at the poles |
| Opt-in finite export | All 17 fields finite. Only the 4,159 affected `scale_0` entries changed |
| Finite export SHA-256 | `12d6371b50830b467c948bd6ff04b34a343885e40fc0df4e633966f11d8d702b` |
| Historical PLY SHA-256 | `c42dc751d748debe93fb6c73f31a2f55ea9c85da36d1a4362b2e2a0bdebfdaf1` |

This is a single-input regression check. Other software versions or GPUs may produce different floating-point results. The historical and repaired outputs have not been compared through a full rendering benchmark.

## Model provenance

The original training checkpoint had SHA-256 `90e4eecd874bd1588cf9528f7f95d133453cdb30f81567bf3fc0b0b328d52783`. We extracted its `model` tensors and checked exact equality after loading the exported files. The two inference files omit the optimizer, run configuration and training paths.

| File | SHA-256 |
|:--|:--|
| `emptydepth3d-heads.pth` | `9b3e0032466da9b12ccfbc129fff2740f6f9999b7c376fe58c3a74675b14aeb0` |
| `full/emptydepth3d-full.pth` | `e8bebc07a571e8dd75b18ab22a6b0f2b390e53e68306c725fd8083c8097d6d8c` |
| DAP `model.pth` | `247f33754976cae1f76cb9a3b9737f336575e8cbd121c382ab1bff18387bc7d3` |

In the reference environment, [assembling the two components](../scripts/download_weights.py) and copying the full backup both produced the same 1,955,939,355 bytes. The assembled file reproduced the archived PLY above. Serialization may differ across PyTorch releases, so the script checks each source file before assembly.

We downloaded all ten files from the [private Hub snapshot](https://huggingface.co/SerejkaP/EmptyDepth3D/tree/b496bd14a69fc26cc16b8d283807faf27bb23edb) into an empty cache with authenticated access. All SHA-256 hashes matched the local originals. On Windows, `--full` fetched the complete checkpoint. Under WSL, the script assembled the downloaded heads and adapter with a local copy of DAP using `--dap`. Both outputs matched the full checkpoint hash above.

We tested both download modes without credentials in a [fresh clone of the public release](https://github.com/SerejkaP/EmptyDepth3D/tree/6a873f6c324a5edf034267ada124e887ac738ac6), using a separate empty Hugging Face cache for each run. The default command downloaded the heads, adapter and [pinned DAP weights](https://huggingface.co/Insta360-Research/DAP-weights/tree/841dee1c335dd1b835903cfd2051cdcf3262eeda). The assembled checkpoint matched the `--full` download byte for byte. All 1,114 tensors matched in name, shape, dtype and value. With the assembled checkpoint and cached OneFormer and LaMa weights, the [quick start example](../README.md#quick-start) reproduced the `--finite-scales` PLY checksum above.

| Stage | Verified contents |
|:--|:--|
| [Base DAP](https://huggingface.co/Insta360-Research/DAP-weights/tree/841dee1c335dd1b835903cfd2051cdcf3262eeda) | 858 backbone and decoder entries under `core` |
| Auxiliary heads, epoch 10 | 858 matching DAP entries plus 192 entries across the three heads |
| Adapter, epoch 30 | All 1,050 earlier entries matched. The adapter added 64 entries |

All 1,114 tensors contained only finite values. We compared the 256 tensors in the compact file against the frozen core by dtype, shape and SHA-256 of the tensor bytes. Four match exactly. They are the weights and biases of two convolutions under `empty_adapter.neck.scratch.refinenet4.resConfUnit1`. The [decoder](../method/src/dap/DAP/depth_anything_v2_metric/depth_anything_v2/dpt.py) passes a single feature map to `refinenet4`. The [fusion block](../method/src/dap/DAP/depth_anything_v2_metric/depth_anything_v2/util/blocks.py) uses that branch only with two inputs. Keeping the four tensors preserves the adapter state dictionary for strict loading.

The [Big LaMa download](https://github.com/Sanster/models/releases/tag/add_big_lama) and the local Torch Hub file both had SHA-256 `344c77bbcb158f17dd143070d1e789f38a66c04202311ae3a258ef66667a9ea9`.

These checks establish equality of saved tensors. They do not recover the training history or resolve redistribution rights. See [model terms and revisions](../THIRD_PARTY_NOTICES.md#separately-obtained-models).

## Adapter depth scale

The [adapter training script](../method/src/dap/structured3d_train/train_adapter.py) sets `max_depth=10`. The [inference builder](../method/src/emptydepth3d/pano_depth.py) sets it to 1. The [adapter](../method/src/dap/scene_dap.py) divides the furnished-depth input by this parameter plus a small constant and scales its output by the parameter.

On `archiviz-flat/00002`, we ran `pred_pano_depth_dap` at 2048 × 1024 with two passes and `depth_scale=100`. Using the same weights, we set only `model.max_depth` in memory to 1, then 10, then 1 again. The core stayed at 1. Both runs at 1 returned identical arrays. Furnished depth and occlusion predictions also matched across settings.

After median alignment, the absolute difference in empty-scene depth divided by the prediction at 1 had a median of 0.128% and a 95th percentile of 0.455% over 2,097,152 pixels. This measures sensitivity to the parameter on one input. Assessing accuracy would require reference depths and a separate comparison.

## One reconstruction evaluated from 150 views

We supplied the PLY to [the evaluator](../benchmark/README.md#evaluate-precomputed-ply-files) as an external scene with `generate=false`. The isolated OB3D input contained only source `00002` and the 150 target views from its scene. Both exports ran in the same separate environment without EmptyDepth3D installed.

| Metric | Archived log | Historical export rerun | Finite export rerun |
|:--|--:|--:|--:|
| LPIPS | 0.456308 | 0.456308 | 0.456308 |
| PSNR | 18.841807 | 18.841807 | 18.841808 |
| SSIM | 0.611347 | 0.611347 | 0.611347 |
| BRISQUE | 68.675986 | 68.675838 | 68.675831 |
| FID | 164.934453 | 164.934453 | 164.933979 |
| Aligned RMSE | 0.2678 | 0.2678 | 0.2678 |
| Coverage | 0.9967 | 0.9967 | 0.9967 |

The historical rerun matched 11 of 13 logged values at their recorded precision, counting the scale factor. Absolute differences were about 7.63 × 10⁻⁸ for PSNR and 1.48 × 10⁻⁴ for BRISQUE. The two new runs differed at 4 of 24,000,000 RGB pixel positions and 415 depth samples across the same views. Both produced finite rendered depths. These counts describe one pair of runs and may include numerical variation. They do not establish equivalence across the dataset.

## Benchmark and data checks

We evaluated precomputed PLY files in a separate environment without EmptyDepth3D. The dependencies came from cached wheels and the installed CLIP distribution at the revision pinned in [eval_requirements.txt](../benchmark/eval_requirements.txt). The training and validation scripts were checked with `--help`. Training, full evaluation and third-party generation were outside these checks.

We checked the [model presets](../benchmark/conf/model/), split size, depth masks, NaN handling, radial conversion and scale. We compared all 16 rows in the [OB3D summary](../benchmark/results/metrics_ob3d_raw.csv) with the four rounded scene tables and verified the [overview](../README.md#results) against the corresponding CSV columns.

### Repeat runs and input validation

We ran the evaluator before and after adding protection for existing outputs. Each pair used the same input PLY. All 13 logged values per source, including the alignment factor, matched at the recorded precision.

| Source | RGB views | Accepted depth views | Aligned RMSE | Coverage |
|:--|--:|--:|--:|--:|
| OB3D `archiviz-flat/00002` | 150 | 150 | 0.2678 | 0.9967 |
| 2D-3D-Semantics `area_1/08a99a5ae2894ef4b360c4e048320789` | 40 | 40 | 1.2430 | 1.0000 |

For OB3D the updated run used `strict_inputs=true`. All 157 PNGs and 151 EXRs, including the panorama and six RGB faces, matched byte for byte. The regenerated historical PLY matched the archived PLY. For 2D-3D-Semantics a second generation attempt stopped at the existing PLY. Evaluation with the default cleanup flags preserved the input PLY and removed temporary renders.

With the local datasets, the [default and strict modes](../benchmark/README.md#input-checks-and-repeat-runs) selected the same ordered source and camera lists for both splits. We compared these lists without running the full benchmark.

### Dataset checks

- All 1,280 numeric entries in Appendix A of the final thesis (tables A.1 through A.6, pages 53–55) matched the six [CSV tables](../benchmark/results/). The two summary tables contain 14 numeric columns each. The four per-scene tables in the thesis omit generation time. The timing column in the scene CSVs repeats the overall OB3D time for each method.
- All 6,992 perspective cameras in the 137-source 2D-3D-Semantics test split shared their corresponding panorama center. The number of target cameras ranged from 10 to 72 per source.
- A geometry check sampled 42,132 directions from 21 perspective images, using the first test panorama in each of the seven area folders and its first three cameras in filename order. With radial panorama depth projected to perspective Z, the median absolute relative discrepancy per folder ranged from 0.036% to 0.079%. This supports the radial convention used in the evaluator for these panoramas.
- The four OB3D test lists contained 25 unique inputs each. Every input had six target faces with RGB, depth and camera files.

### Reading the historical numbers

- The CSV summaries are the reference for the README. The OB3D **Ours** aligned RMSE is 0.6187 in the CSV and 0.6186 in the full log. For **Inpainting+depth** the corresponding values are 0.6570 and 0.6569. These differences are consistent with rounding before averaging.
- The **Ours** log has 15,000 RGB views and 14,955 accepted depth views. The 45 omitted depth comparisons are in Classroom. Their absence matters when interpreting coverage.
- The OB3D **Ours with occ_mask** table gives 2.85 seconds. The final log segment covers 75 reconstructions. Combining the archived timing records for 100 gives about 2.81 seconds. The stored number remains unchanged.
- The benchmark accepts external results as precomputed scenes. The historical generation commands for those methods could not be recovered. The CSVs preserve the reported comparisons without implying that all generators can be rerun here.
