# Code, models and data

The root [MIT license](LICENSE) and [benchmark license](benchmark/LICENSE) accompany the original project and evaluation code. The reconstruction package retains its [Apache 2.0 license](method/LICENSE). Components below carry their own notices and terms. The repository contains no model weights.

## Bundled code

| Component | Origin and scope |
|:--|:--|
| WorldGen | The panorama utilities, segmentation, LaMa integration and splat representation derive from [WorldGen](https://github.com/ZiYang-xie/WorldGen), copyright 2025 Ziyang Xie. See [Apache 2.0](method/LICENSE). EmptyDepth3D adds the background geometry pipeline, removes an unconditional debug image write and provides an optional polar-width correction for PLY export. |
| DAP | [Bundled subset](method/src/dap/DAP/) of [DAP revision 3bc3fa5](https://github.com/Insta360-Research-Team/DAP/tree/3bc3fa5c45d3d72642500614d3f0d5d169c6f202), copyright 2025 Insta360 Research Team. The [MIT notice](method/src/dap/DAP/LICENSE) accompanies this snapshot. EmptyDepth3D resolves the local DINOv3 directory relative to the module. The [upstream license subsequently changed](https://github.com/Insta360-Research-Team/DAP/commit/595492dba4eabf741aaa549f87c767facb82275b). Check the revision you use. |
| DINOv3 | We acknowledge the use of [DINOv3](https://github.com/facebookresearch/dinov3) materials from Meta Platforms, Inc. and affiliates, subject to the [included DINOv3 License Agreement](method/src/dap/DAP/depth_anything_v2_metric/depth_anything_v2/dinov3/LICENSE.md). The local Torch Hub entry point exposes the ViT-L/16 backbone used in SceneDAP. |
| Depth Anything V2 and DINOv2 | Code included via DAP retains the original source headers. See [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) and [DINOv2](https://github.com/facebookresearch/dinov2). Pretrained model variants can have different terms. |
| NIQE | [The standalone implementation](benchmark/utils/niqe.py) and reference statistics derive from [BasicSR](https://github.com/XPixelGroup/BasicSR/blob/master/LICENSE/README.md). The implementation was adapted to run without the rest of BasicSR. See [Apache 2.0](method/LICENSE). |

## Separately obtained models

- Sergei Pisarenko licenses his contributions to the EmptyDepth3D weights under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The compact file includes three auxiliary heads and an empty-room adapter. The [training script](method/src/dap/structured3d_train/train_adapter.py) initializes the adapter neck from matching DAP depth-head tensors. The full SceneDAP checkpoint also includes the frozen DAP core.
- The [download script](scripts/download_weights.py) selects [DAP revision 841dee1](https://huggingface.co/Insta360-Research/DAP-weights/blob/841dee1c335dd1b835903cfd2051cdcf3262eeda/LICENSE), copyright 2025 Insta360 Research Team, under CC BY-NC 4.0. [Revision 558e9ac](https://huggingface.co/Insta360-Research/DAP-weights/blob/558e9ac84efbcb46dc8c47b32c73b333d95f4f0d/LICENSE) carried an MIT notice for the same [file hash](docs/verification.md#model-provenance). Matching bytes alone cannot identify which license accompanied an earlier download.
- The [DINOv3 agreement](method/src/dap/DAP/depth_anything_v2_metric/depth_anything_v2/dinov3/LICENSE.md) governs DINOv3 materials and their derivatives. Preserve the applicable DAP notices and include the DINOv3 agreement when sharing those materials. The [Structured3D Terms of Use](https://drive.google.com/open?id=13ZwWpU_557ZQccwOUJ8H5lvXD7MeZFMa) cover the training dataset. See [Structured3D by Zheng et al., ECCV 2020](https://structured3d-dataset.org/).
- The main configuration uses [OneFormer ADE20K Swin-L](https://huggingface.co/shi-labs/oneformer_ade20k_swin_large) and [LaMa](https://github.com/advimman/lama) through the [Big LaMa TorchScript distribution](https://github.com/Sanster/models/releases/tag/add_big_lama).
- The benchmark uses [OpenAI CLIP](https://github.com/openai/CLIP), [LPIPS](https://github.com/richzhang/PerceptualSimilarity), [PIQ](https://github.com/photosynthesis-team/piq) and [gsplat](https://github.com/nerfstudio-project/gsplat).

## Data and demonstration

The training and evaluation datasets are distributed by [Structured3D](https://structured3d-dataset.org/), [Stanford 2D-3D-Semantics](https://github.com/alexsax/2D-3D-Semantics) and [OB3D](https://github.com/gsisaoki/Omnidirectional_Blender_3D_Dataset). Obtain the full datasets from their authors. The [apartment example](assets/README.md#apartment-example) includes an OB3D panorama, a depth map, a camera comparison and the reconstruction pipeline figure. See the example for attribution and sharing terms.
