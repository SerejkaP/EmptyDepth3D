import torch
import numpy as np
import cv2
from PIL import Image
from .pano_depth import (
    build_dap_depth_model,
    pred_pano_depth_dap,
    UNCERTAIN_OCCLUSION,
)
from .pano_inpaint import build_inpaint_model, inpaint_pano
from .pano_seg import build_segment_model, seg_pano_fg
from .utils.splat_utils import convert_rgbd_to_gs, SplatFile, merge_splats
from typing import Optional


class EmptyDepth3D:
    def __init__(
        self,
        inpaint_bg: bool = False,
        with_empty_depth: bool = True,
        with_occlusion_segmentation: bool = True,
        device: torch.device = "cuda",
        dap_weights_path: Optional[str] = None,
        dap_depth_scale: float = 100.0,
        dap_num_passes: int = 2,
        dap_filter_flying: bool = True,
        dap_flying_canny_low: int = 60,
        dap_flying_canny_high: int = 150,
        dap_flying_dilate_iters: int = 2,
        dap_flying_band_window: int = 11,
        dap_flying_snap_rel: float = 0.15,
        occ_fill_threshold: float = 0.85,
        use_boundary_correction: bool = True,
        use_bilateral_correction: bool = False,
        bilateral_d: int = 9,
        bilateral_sigma_color: float = 0.3,
        bilateral_sigma_space: float = 9.0,
    ):
        self.device = device
        self.dap_depth_scale = dap_depth_scale
        self.dap_num_passes = dap_num_passes
        self.dap_filter_flying = dap_filter_flying
        self.dap_flying_canny_low = dap_flying_canny_low
        self.dap_flying_canny_high = dap_flying_canny_high
        self.dap_flying_dilate_iters = dap_flying_dilate_iters
        self.dap_flying_band_window = dap_flying_band_window
        self.dap_flying_snap_rel = dap_flying_snap_rel
        self.occ_fill_threshold = occ_fill_threshold
        self.use_boundary_correction = use_boundary_correction
        self.use_bilateral_correction = use_bilateral_correction
        self.bilateral_d = bilateral_d
        self.bilateral_sigma_color = bilateral_sigma_color
        self.bilateral_sigma_space = bilateral_sigma_space

        if dap_weights_path is None:
            raise ValueError(
                "dap_weights_path must be provided when depth_backend='dap'"
            )
        self.dap_model = build_dap_depth_model(dap_weights_path, device)

        self.with_empty_depth = with_empty_depth
        if not with_empty_depth and not inpaint_bg:
            print(
                "!!!Warning!!! If you don't use empty_depth, you should use inpaint_bg=True"
            )
            print("inpain_bg set as True")
            inpaint_bg = True

        self.with_occlusion_segmentation = with_occlusion_segmentation
        if not with_occlusion_segmentation:
            if not inpaint_bg:
                print(
                    "!!!Warning!!! If you use segmentation, you should use inpaint_bg=True"
                )
                print("inpain_bg set as True")
                inpaint_bg = True
            self.seg_processor, self.seg_model = build_segment_model(device)

        self.inpaint_bg = inpaint_bg
        if inpaint_bg:
            self.inpaint_pipe = build_inpaint_model(device)

    def depth2gs(self, predictions) -> SplatFile:
        rgb = predictions["rgb"]
        distance = predictions["distance"]
        rays = predictions["rays"]
        splat = convert_rgbd_to_gs(rgb, distance, rays)
        return splat

    def _get_fg_mask(self, init_pred: dict) -> np.ndarray:
        pred_occ = init_pred["pred_occ"]  # (H, W) [0, 1]
        return (pred_occ > self.occ_fill_threshold).cpu().numpy().astype(np.uint8)

    def _correct_bg_depth(
        self,
        init_dist_np: np.ndarray,
        bg_dist_np: np.ndarray,
        mask_bool: np.ndarray,
        bg_mask: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        from scipy.ndimage import distance_transform_edt

        bg_dist_corrected = np.zeros_like(init_dist_np)

        if not self.use_boundary_correction:
            bg_dist_corrected[mask_bool] = bg_dist_np[mask_bool]
            return bg_dist_corrected

        # Boundary ring correction
        mask_uint8 = mask_bool.astype(np.uint8)
        ring_kernel = np.ones((21, 21), np.uint8)
        ring_outer = cv2.dilate(mask_uint8, ring_kernel, iterations=1).astype(bool)
        ring_np = ring_outer & ~mask_bool & (init_dist_np > 0) & (bg_dist_np > 0)
        if bg_mask is not None:
            ring_np = ring_np & bg_mask

        correction_map = np.zeros_like(init_dist_np)
        correction_map[ring_np] = init_dist_np[ring_np] - bg_dist_np[ring_np]

        if ring_np.any():
            _, nearest_idx = distance_transform_edt(~ring_np, return_indices=True)
            interp_correction = correction_map[
                nearest_idx[0][mask_bool],
                nearest_idx[1][mask_bool],
            ]
        else:
            # Fallback: global median scale on confirmed background pixels only
            valid = (init_dist_np > 0) & (bg_dist_np > 0) & ~mask_bool
            if bg_mask is not None:
                valid = valid & bg_mask
            scale = (
                np.median(init_dist_np[valid]) / np.median(bg_dist_np[valid])
                if valid.any()
                else 1.0
            )
            print(f"  [depth_correction] fallback global scale: {scale:.3f}")
            interp_correction = bg_dist_np[mask_bool] * scale - bg_dist_np[mask_bool]

        bg_dist_corrected[mask_bool] = bg_dist_np[mask_bool] + interp_correction

        if ring_np.any():
            ring_depths = init_dist_np[ring_np]
            d_lo = np.percentile(ring_depths, 2) * 0.5
            d_hi = np.percentile(ring_depths, 98) * 2.5
            outlier = mask_bool & (
                (bg_dist_corrected < d_lo) | (bg_dist_corrected > d_hi)
            )
            bg_dist_corrected[outlier] = 0.0

        if not self.use_bilateral_correction:
            return bg_dist_corrected

        # Bilateral filtering
        # Fill zeros outside mask with nearest valid depth so the filter has
        # valid context at the boundary (avoids pull-to-zero artefacts).
        zero_mask = bg_dist_corrected == 0
        if zero_mask.any() and (~zero_mask).any():
            _, nn_idx = distance_transform_edt(zero_mask, return_indices=True)
            filled = bg_dist_corrected.copy()
            filled[zero_mask] = bg_dist_corrected[
                nn_idx[0][zero_mask], nn_idx[1][zero_mask]
            ]
        else:
            filled = bg_dist_corrected

        smoothed = cv2.bilateralFilter(
            filled,
            self.bilateral_d,
            self.bilateral_sigma_color,
            self.bilateral_sigma_space,
        )
        bg_dist_corrected[mask_bool] = smoothed[mask_bool]

        return bg_dist_corrected

    def _empty_depth_bg_splat(self, init_pred: dict, pano_image: Image) -> SplatFile:
        pred_occ = init_pred["pred_occ"]  # (H, W) [0, 1]
        depth_empty = init_pred["depth_empty"]  # (H, W) float32
        pixel_labels = init_pred.get("pixel_labels")  # (H, W) uint8 or None

        fill_mask = pred_occ > self.occ_fill_threshold
        if pixel_labels is not None:
            fill_mask = fill_mask | (pixel_labels == UNCERTAIN_OCCLUSION)

        device = init_pred["rgb"].device
        mask_bool = fill_mask.cpu().numpy().astype(bool)
        bg_mask = (init_pred["pred_occ"] < self.occ_fill_threshold).cpu().numpy()
        bg_dist_corrected = self._correct_bg_depth(
            init_pred["distance"].cpu().numpy(),
            depth_empty.cpu().numpy(),
            mask_bool,
            bg_mask=bg_mask,
        )
        bg_distance = torch.from_numpy(bg_dist_corrected).to(device)

        init_dist = init_pred["distance"]
        fg_intrusion = (init_dist > 0) & (bg_distance > 0) & (bg_distance < init_dist)
        bg_distance[fg_intrusion] = 0.0

        rgb = init_pred["rgb"]
        if self.inpaint_bg:
            inpainted_rgb = inpaint_pano(
                self.inpaint_pipe, pano_image, mask_bool.astype(np.uint8)
            )
            rgb = torch.from_numpy(np.array(inpainted_rgb)).to(device)

        return self.depth2gs(
            {
                "rgb": rgb,
                "distance": bg_distance,
                "rays": init_pred["rays"],
            }
        )

    def _inpainted_pano_bg_splat(self, init_pred: dict, pano_image: Image) -> SplatFile:
        pred_occ = init_pred["pred_occ"]  # (H, W) [0, 1]
        pixel_labels = init_pred.get("pixel_labels")  # (H, W) uint8 or None

        fill_mask = pred_occ > self.occ_fill_threshold
        if pixel_labels is not None:
            fill_mask = fill_mask | (pixel_labels == UNCERTAIN_OCCLUSION)

        mask_bool = fill_mask.cpu().numpy().astype(bool)

        inpainted_rgb = inpaint_pano(
            self.inpaint_pipe, pano_image, mask_bool.astype(np.uint8)
        )
        rgb = torch.from_numpy(np.array(inpainted_rgb)).to(self.device)

        depth_result = self._pred_pano_depth(inpainted_rgb)

        device = init_pred["rgb"].device
        bg_mask = (init_pred["pred_occ"] < self.occ_fill_threshold).cpu().numpy()
        bg_dist_corrected = self._correct_bg_depth(
            init_pred["distance"].cpu().numpy(),
            depth_result["distance"].cpu().numpy(),
            mask_bool,
            bg_mask=bg_mask,
        )
        bg_distance = torch.from_numpy(bg_dist_corrected).to(device)

        init_dist = init_pred["distance"]
        fg_intrusion = (init_dist > 0) & (bg_distance > 0) & (bg_distance < init_dist)
        bg_distance[fg_intrusion] = 0.0

        return self.depth2gs(
            {
                "rgb": rgb,
                "distance": bg_distance,
                "rays": init_pred["rays"],
            }
        )

    def _pred_pano_depth(self, pano_image: Image.Image) -> dict:
        return pred_pano_depth_dap(
            self.dap_model,
            pano_image,
            depth_scale=self.dap_depth_scale,
            num_passes=self.dap_num_passes,
            filter_flying=self.dap_filter_flying,
            flying_canny_low=self.dap_flying_canny_low,
            flying_canny_high=self.dap_flying_canny_high,
            flying_dilate_iters=self.dap_flying_dilate_iters,
            flying_band_window=self.dap_flying_band_window,
            flying_snap_rel=self.dap_flying_snap_rel,
        )

    @torch.inference_mode()
    def generate_world(self, pano_image: Image.Image) -> SplatFile:
        init_pred = self._pred_pano_depth(pano_image)

        if not self.with_occlusion_segmentation:
            fg_mask = seg_pano_fg(self.seg_processor, self.seg_model, pano_image)
            init_pred["pred_occ"] = (
                torch.from_numpy(fg_mask).to(self.device).float()
            )

        # Оригинальная панорама в 3D.
        original_splat = self.depth2gs(init_pred)

        if self.with_empty_depth:
            # empty_depth + inpainting.
            bg_fill_splat = self._empty_depth_bg_splat(init_pred, pano_image)
        else:
            # inpainting -> predict new depth
            bg_fill_splat = self._inpainted_pano_bg_splat(init_pred, pano_image)

        result = merge_splats(original_splat, bg_fill_splat)

        return result
