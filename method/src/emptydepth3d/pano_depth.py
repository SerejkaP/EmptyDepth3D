import os
import sys
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import NamedTuple


def _ensure_dap_in_path():
    import dap as _dap_pkg

    dap_pkg_dir = os.path.dirname(_dap_pkg.__file__)
    dap_root = os.path.join(dap_pkg_dir, "DAP")
    if dap_root not in sys.path:
        sys.path.insert(0, dap_root)
    if dap_pkg_dir not in sys.path:
        sys.path.insert(0, dap_pkg_dir)
    return dap_root


def _flying_pixel_mask(
    distance: torch.Tensor,
    *,
    canny_low: int = 60,
    canny_high: int = 150,
    dilate_iters: int = 1,
) -> torch.Tensor:
    """
    Находит "расплывшиеся" по глубине между передним и задним планом пиксели.
    Повторяет логику find_depth_edge из Pano2Room
    """
    import cv2

    device = distance.device

    depth_np = distance.cpu().numpy()
    gray = (depth_np / (depth_np.max() + 1e-6) * 255).astype(np.uint8)

    edges = cv2.Canny(gray, canny_low, canny_high)

    if dilate_iters > 0:
        kernel = np.ones((3, 3), np.uint8)
        edges = cv2.dilate(edges, kernel, iterations=dilate_iters)

    return torch.from_numpy(edges.astype(bool)).to(device)


STABLE_FOREGROUND: int = 0
STABLE_BACKGROUND: int = 1
UNCERTAIN_OCCLUSION: int = 2  # удаляются


class DepthClassification(NamedTuple):
    """Full output of _classify_depth_pixels."""

    labels: torch.Tensor  # (H, W) - 0, 1, 2
    depth_fg: torch.Tensor  # (H, W) float32, local foreground depth (min in window)
    depth_bg: torch.Tensor  # (H, W) float32, local background depth (max in window)


def _classify_depth_pixels(
    distance: torch.Tensor,
    *,
    canny_low: int = 60,
    canny_high: int = 150,
    band_dilate: int = 2,
    window_size: int = 11,
    snap_rel: float = 0.15,
) -> torch.Tensor:
    device = distance.device
    padding = window_size // 2

    # Occlusion band
    band = _flying_pixel_mask(
        distance,
        canny_low=canny_low,
        canny_high=canny_high,
        dilate_iters=band_dilate,
    )

    # Local foreground / background depth
    disparity = 1.0 / distance.clamp(min=1e-3)
    d4 = disparity.unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)

    # max disparity in window  ->  minimum distance  ->  foreground surface
    depth_fg = 1.0 / F.max_pool2d(
        d4,
        kernel_size=window_size,
        stride=1,
        padding=padding,
    ).squeeze(0).squeeze(0).clamp(min=1e-3)

    # min disparity in window  ->  maximum distance  ->  background surface
    depth_bg = 1.0 / (
        -F.max_pool2d(
            -d4,
            kernel_size=window_size,
            stride=1,
            padding=padding,
        )
    ).squeeze(0).squeeze(0).clamp(min=1e-3)

    depth_range = (depth_bg - depth_fg).clamp(min=1e-6)

    # Relative position in [depth_fg, depth_bg]
    rel = (distance - depth_fg) / depth_range  # 0 = fg surface, 1 = bg surface

    fg_close = rel <= snap_rel
    bg_close = rel >= (1.0 - snap_rel)

    # Label assignment
    labels = torch.full(
        distance.shape, STABLE_FOREGROUND, dtype=torch.uint8, device=device
    )
    labels[bg_close] = STABLE_BACKGROUND
    labels[fg_close] = STABLE_FOREGROUND  # fg wins tie

    # Override with UNCERTAIN only inside the band where depth is ambiguous.
    labels[band & ~fg_close & ~bg_close] = UNCERTAIN_OCCLUSION

    return DepthClassification(labels=labels, depth_fg=depth_fg, depth_bg=depth_bg)


def build_dap_depth_model(weights_path: str, device: torch.device = "cuda"):
    import types

    _ensure_dap_in_path()
    from scene_dap import SceneDAP

    args = types.SimpleNamespace(
        midas_model_type="vitl",
        fine_tune_type="hypersim",
        min_depth=0.01,
        max_depth=1.0,
        train_decoder=True,
    )
    state = torch.load(os.path.expanduser(weights_path), map_location="cpu", weights_only=True)
    state = state.get("model", state)
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = SceneDAP(args)
    # A base DAP checkpoint would leave the scene heads or adapter untrained.
    model.load_state_dict(state, strict=True)
    print(f"SceneDAP loaded {len(state)} tensors.")
    model.eval()
    model = model.to(device)
    return model


def pred_pano_depth_dap(
    model,
    image: Image.Image,
    depth_scale: float = 10.0,
    num_passes: int = 2,
    blend_width: int = 128,
    filter_flying: bool = True,
    flying_canny_low: int = 60,
    flying_canny_high: int = 150,
    flying_dilate_iters: int = 2,
    flying_band_window: int = 11,
    flying_snap_rel: float = 0.15,
):
    import cv2

    img_rgb = np.array(image)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    H, W = img_bgr.shape[:2]

    blend_width = min(blend_width, W // (2 * max(num_passes, 1)))

    # Multi-pass inference
    depth_passes = []
    occ_passes = []
    empty_depth_passes = []
    shifts = [round(W * i / num_passes) for i in range(num_passes)]

    for shift in shifts:
        img_shifted = np.roll(img_bgr, shift, axis=1)
        depth, empty_depth, occ = model.infer_image(img_shifted, input_size=518)
        depth = depth.astype(np.float32)
        empty_depth = empty_depth.astype(np.float32)
        occ = occ.astype(np.float32)
        depth_passes.append(np.roll(depth, -shift, axis=1))
        empty_depth_passes.append(np.roll(empty_depth, -shift, axis=1))
        occ_passes.append(np.roll(occ, -shift, axis=1))

    # Scale-match
    half_band = max(blend_width, W // 8)
    cx = W // 2
    ref_mean = depth_passes[0][:, cx - half_band : cx + half_band].mean()
    for i in range(1, num_passes):
        src_mean = depth_passes[i][:, cx - half_band : cx + half_band].mean()
        if src_mean > 1e-6:
            scale = ref_mean / src_mean
            depth_passes[i] *= scale
            empty_depth_passes[i] *= scale

    # Cosine blend weights
    x = np.arange(W, dtype=np.float32)
    weights = np.zeros((num_passes, W), dtype=np.float32)
    for i, shift in enumerate(shifts):
        dist = np.minimum(
            np.abs(x - shift) % W,
            W - np.abs(x - shift) % W,
        )
        alpha = np.clip(dist / blend_width, 0.0, 1.0)
        weights[i] = (1 - np.cos(alpha * np.pi)) / 2

    weight_sum = weights.sum(axis=0, keepdims=True).clip(min=1e-6)
    weights /= weight_sum  # (num_passes, W)

    depth_raw = sum(depth_passes[i] * weights[i][None, :] for i in range(num_passes))
    occ_blended = sum(occ_passes[i] * weights[i][None, :] for i in range(num_passes))
    empty_depth_raw = sum(
        empty_depth_passes[i] * weights[i][None, :] for i in range(num_passes)
    )

    depth_meters = depth_raw * depth_scale
    empty_depth_meters = _scale_depth(depth_meters, empty_depth_raw, occ_blended)
    # empty_depth_meters = empty_depth_raw  # * depth_scale

    # Ray directions
    device = next(model.parameters()).device

    i_coords = torch.arange(H, dtype=torch.float32, device=device)
    j_coords = torch.arange(W, dtype=torch.float32, device=device)

    lat = ((i_coords + 0.5) / H - 0.5) * torch.pi
    lon = ((j_coords + 0.5) / W - 0.5) * 2 * torch.pi

    lat_grid, lon_grid = torch.meshgrid(lat, lon, indexing="ij")  # (H, W)

    rx = torch.cos(lat_grid) * torch.sin(lon_grid)
    ry = torch.sin(lat_grid)
    rz = torch.cos(lat_grid) * torch.cos(lon_grid)
    rays = torch.stack([rx, ry, rz], dim=-1)  # (H, W, 3)

    rgb = torch.from_numpy(img_rgb).to(device)  # (H, W, 3) uint8
    distance = torch.from_numpy(depth_meters).to(device).float()  # (H, W)
    pred_occ = torch.from_numpy(occ_blended).to(device).float()  # (H, W) [0, 1]
    depth_empty = torch.from_numpy(empty_depth_meters).to(device).float()  # (H, W)

    classification = None
    if filter_flying:
        classification = _classify_depth_pixels(
            distance,
            canny_low=flying_canny_low,
            canny_high=flying_canny_high,
            band_dilate=flying_dilate_iters,
            window_size=flying_band_window,
            snap_rel=flying_snap_rel,
        )
        # зануляет артефакты, чтобы они не участвовали дальше
        distance = distance.masked_fill(
            classification.labels == UNCERTAIN_OCCLUSION, 0.0
        )

    depth = distance * rz  # Z-depth

    return {
        "rgb": rgb,
        "depth": depth,
        "distance": distance,
        "rays": rays,
        "pred_occ": pred_occ,
        "depth_empty": depth_empty,
        "pixel_labels": classification.labels if classification is not None else None,
        "depth_classification": classification,
    }


def _scale_depth(
    pred_depth: np.ndarray,
    pred_depth_empty: np.ndarray,
    pred_occ: np.ndarray,
    occ_threshold=0.85,
) -> np.ndarray:
    mask_occ = pred_occ > occ_threshold
    mask_pred = (pred_depth > 0) & (pred_depth < 1e8) & ~mask_occ
    mask_empty_pred = (pred_depth_empty > 0) & (pred_depth_empty < 1e8)
    empty_depth_scale = float(
        np.median(pred_depth[mask_pred]) / np.median(pred_depth_empty[mask_empty_pred])
    )
    empty_depth_scale = (
        empty_depth_scale
        if empty_depth_scale > 0 and np.isfinite(empty_depth_scale)
        else 1.0
    )
    scaled = empty_depth_scale * pred_depth_empty

    return scaled
