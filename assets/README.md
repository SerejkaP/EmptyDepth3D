# Demonstration and method figures

## Apartment example

The examples below use OB3D, scene `archiviz-flat`, `Non-Egocentric`, source `00002`.

| File | Provenance |
|:--|:--|
| [Input panorama](archiviz-flat-00002.png) | Original OB3D `images/00002_rgb.png`, with the source workstation path removed from the File metadata field. The image data is unchanged. |
| [Empty-room depth](empty-depth.png) | Full distance estimate from the [preview script](../examples/preview_depth.py) and the thesis checkpoint. The plot uses a per-image linear scale and the Magma color map. |
| [Camera motion](archiviz-flat.gif) | Pairs of archived 480 × 480 renders from the same camera path, frames 0 through 45 at 15 fps, placed side by side and encoded at 10 fps. The left half uses `without_empty_with_seg` and the right half uses `emptydepth3d_with_seg`. Both use the original PLY export. |
| [Reconstruction pipeline](emptydepth3d-pipeline.png) | Figure 4.1 from Sergei Pisarenko's master's thesis. The 2920 × 1540 PNG retains the original image data and omits the embedded draw.io project. |

These are visual examples from a single scene. The clip illustrates camera motion and residual artifacts. The [reported scores](../benchmark/results/metrics_ob3d_raw.csv) use the evaluation camera protocol across all four scenes.

The source scene is [Private Flat by Flavio Della Tommasa](https://blenderartists.org/t/private-flat/1294642/19), available as a [Blender demo file](https://download.blender.org/demo/cycles/flat-archiviz.blend). [OB3D Appendix C.1, Table 6](https://arxiv.org/html/2505.20126v1#A3.SS1) lists the underlying scene under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and the OB3D dataset under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

Credit the [OB3D authors](https://arxiv.org/abs/2505.20126), the scene artist and Sergei Pisarenko for the reconstruction visualizations. The OB3D sample and adapted visuals here are shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## SceneDAP heads

The [vector diagram](scenedap-heads.svg) follows Figure 4.3 from Sergei Pisarenko's master's thesis. The [editable draw.io source](scenedap-heads.drawio) preserves the layout and corrects the spelling of “Empty Depth” and “Veracity Map”. The [method guide](../method/README.md#scenedap-and-the-emptydepth-adapter) explains how the adapter uses the four prediction maps.
