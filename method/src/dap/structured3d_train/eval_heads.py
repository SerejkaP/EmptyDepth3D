# Evaluate SceneDAP occ/bnd/vis heads on the Structured3D validation split.
# The val split matches train_heads.py: all_scenes[-val_scenes:] (default 300).
#
# python structured3d_train/eval_heads.py \
#     --data_root datasets/Structured3D \
#     --weights   checkpoints/scene_dap/last.pth \
#     --out_dir   checkpoints/scene_dap_eval

import os
import sys
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from argparse import Namespace
from torch.utils.data import DataLoader
from tqdm import tqdm


TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TRAIN_DIR)
DAP_DIR = os.path.join(ROOT_DIR, "DAP")

sys.path.insert(0, TRAIN_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, DAP_DIR)

from scene_dap import SceneDAP
from dataset import Structured3DPanoDataset, IMAGENET_MEAN, IMAGENET_STD


POS_WEIGHT_OCC = 33.0
POS_WEIGHT_BND = 27.0


def weighted_bce(pred: torch.Tensor, gt: torch.Tensor, pos_weight: float) -> torch.Tensor:
    weight = torch.where(gt > 0.5, gt.new_full(gt.shape, pos_weight), torch.ones_like(gt))
    return F.binary_cross_entropy(pred, gt, weight=weight)


def build_model(weights_path: str, device: torch.device) -> SceneDAP:
    args = Namespace(
        midas_model_type="vitl",
        fine_tune_type="none",
        min_depth=0.001,
        max_depth=1.0,
        train_decoder=True,
    )
    model = SceneDAP(args).to(device)

    state = torch.load(weights_path, map_location=device)
    if "model" in state:
        state = state["model"]
    if any(k.startswith("module.") for k in state.keys()):
        state = {k[len("module."):]: v for k, v in state.items()}

    own_state = model.state_dict()
    to_load = {k: v for k, v in state.items() if k in own_state and own_state[k].shape == v.shape}
    missing = [k for k in own_state if k not in to_load]
    model.load_state_dict(to_load, strict=False)
    print(f"Loaded  {len(to_load):4d} tensors from checkpoint.")
    print(f"Skipped {len(missing):4d} tensors.")
    return model


def evaluate(model: SceneDAP, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    use_amp = device.type == "cuda"

    occ_bce = bnd_bce = vis_mse = vis_mae = 0.0
    occ_tp = occ_fp = occ_fn = 0.0
    bnd_tp = bnd_fp = bnd_fn = 0.0

    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            rgb, gt_occ, gt_bnd, gt_vis = (t.to(device) for t in batch)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(rgb)

            p_occ = out["pred_occ"].float()
            p_bnd = out["pred_bnd"].float()
            p_vis = out["pred_vis"].float()

            occ_bce += weighted_bce(p_occ, gt_occ, POS_WEIGHT_OCC).item()
            bnd_bce += weighted_bce(p_bnd, gt_bnd, POS_WEIGHT_BND).item()
            vis_mse += F.mse_loss(p_vis, gt_vis).item()
            vis_mae += (p_vis - gt_vis).abs().mean().item()

            pred_occ_b = (p_occ > 0.5).float()
            gt_occ_b = (gt_occ > 0.5).float()
            occ_tp += (pred_occ_b * gt_occ_b).sum().item()
            occ_fp += (pred_occ_b * (1 - gt_occ_b)).sum().item()
            occ_fn += ((1 - pred_occ_b) * gt_occ_b).sum().item()

            pred_bnd_b = (p_bnd > 0.5).float()
            gt_bnd_b = (gt_bnd > 0.5).float()
            bnd_tp += (pred_bnd_b * gt_bnd_b).sum().item()
            bnd_fp += (pred_bnd_b * (1 - gt_bnd_b)).sum().item()
            bnd_fn += ((1 - pred_bnd_b) * gt_bnd_b).sum().item()

    def _prf(tp, fp, fn):
        p = tp / (tp + fp + 1e-8)
        r = tp / (tp + fn + 1e-8)
        f1 = 2 * p * r / (p + r + 1e-8)
        return f1, p, r

    def _iou(tp, fp, fn):
        return tp / (tp + fp + fn + 1e-8)

    n = len(loader)
    occ_f1, occ_p, occ_r = _prf(occ_tp, occ_fp, occ_fn)
    occ_iou = _iou(occ_tp, occ_fp, occ_fn)

    bnd_f1, bnd_p, bnd_r = _prf(bnd_tp, bnd_fp, bnd_fn)
    bnd_iou = _iou(bnd_tp, bnd_fp, bnd_fn)

    return {
        "occ_bce": occ_bce / n,
        "occ_f1": occ_f1,
        "occ_precision": occ_p,
        "occ_recall": occ_r,
        "occ_iou": occ_iou,
        "bnd_bce": bnd_bce / n,
        "bnd_f1": bnd_f1,
        "bnd_precision": bnd_p,
        "bnd_recall": bnd_r,
        "bnd_iou": bnd_iou,
        "vis_mse": vis_mse / n,
        "vis_mae": vis_mae / n,
    }


_VIZ_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_VIZ_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def visualize_predictions(
    model: SceneDAP,
    loader: DataLoader,
    device: torch.device,
    save_path: str,
    max_samples: int = 4,
) -> None:
    model.eval()
    batch = next(iter(loader))
    n = min(max_samples, batch[0].shape[0])
    rgb, gt_occ, gt_bnd, gt_vis = (t[:n].to(device) for t in batch)

    use_amp = device.type == "cuda"
    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(rgb)

    pred_occ = out["pred_occ"].float().cpu()
    pred_bnd = out["pred_bnd"].float().cpu()
    pred_vis = out["pred_vis"].float().cpu()
    rgb_cpu = (rgb.float().cpu() * _VIZ_STD + _VIZ_MEAN).clamp(0, 1)
    gt_occ, gt_bnd, gt_vis = gt_occ.cpu(), gt_bnd.cpu(), gt_vis.cpu()

    col_labels = ["RGB GT", "GT occ", "Pred occ", "GT bnd", "Pred bnd", "GT vis", "Pred vis"]
    cmaps = ["none", "Reds", "Reds", "Blues", "Blues", "Greens", "Greens"]
    n_cols = len(col_labels)

    fig, axes = plt.subplots(n, n_cols, figsize=(n_cols * 3.5, n * 1.8), squeeze=False)

    for i in range(n):
        imgs = [
            rgb_cpu[i].permute(1, 2, 0).numpy(),
            gt_occ[i, 0].numpy(),
            pred_occ[i, 0].numpy(),
            gt_bnd[i, 0].numpy(),
            pred_bnd[i, 0].numpy(),
            gt_vis[i, 0].numpy(),
            pred_vis[i, 0].numpy(),
        ]
        for j, (img, cmap) in enumerate(zip(imgs, cmaps)):
            ax = axes[i, j]
            if cmap == "none":
                ax.imshow(img)
            else:
                ax.imshow(img, cmap=cmap, vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(col_labels[j], fontsize=9, pad=3)

    plt.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> viz saved: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SceneDAP occ/bnd/vis heads on Structured3D"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--weights",
        default="checkpoints/scene_dap/best.pth",
        help="Checkpoint with trained occ/bnd/vis heads (from train_heads.py)",
    )
    parser.add_argument("--out_dir", default="checkpoints/scene_dap_eval")
    parser.add_argument("--furnishing", default="full", choices=["empty", "simple", "full"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--val_scenes",
        type=int,
        default=300,
        help="Number of last (sorted) scenes reserved for validation — must match train_heads.py",
    )
    parser.add_argument("--max_viz_samples", type=int, default=4)
    parser.add_argument(
        "--quick_test",
        action="store_true",
        help="Smoke-run: same 25 val scenes as quick_test in train_heads.py",
    )
    cfg = parser.parse_args()

    if cfg.quick_test:
        cfg.batch_size = 2
        cfg.num_workers = 2

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    all_scenes = sorted(
        d
        for d in os.listdir(cfg.data_root)
        if d.startswith("scene_") and os.path.isdir(os.path.join(cfg.data_root, d))
    )
    val_scenes = all_scenes[100:125] if cfg.quick_test else all_scenes[-cfg.val_scenes:]
    print(f"Val scenes: {len(val_scenes)}")

    val_ds = Structured3DPanoDataset(cfg.data_root, val_scenes, cfg.furnishing)
    print(f"Val samples: {len(val_ds)}")

    val_loader = DataLoader(
        val_ds,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    weights_path = (
        cfg.weights
        if os.path.isabs(cfg.weights)
        else os.path.normpath(os.path.join(ROOT_DIR, cfg.weights))
    )
    model = build_model(weights_path, device)

    os.makedirs(cfg.out_dir, exist_ok=True)
    viz_path = os.path.join(cfg.out_dir, "eval_heads.png")

    print("\n--- Визуализация ---")
    visualize_predictions(model, val_loader, device, viz_path, cfg.max_viz_samples)

    print("\n--- Метрики ---")
    metrics = evaluate(model, val_loader, device)

    print(
        f"  occ  | BCE: {metrics['occ_bce']:.4f} "
        f" F1: {metrics['occ_f1']:.4f} "
        f" P: {metrics['occ_precision']:.4f} "
        f" R: {metrics['occ_recall']:.4f} "
        f" IoU: {metrics['occ_iou']:.4f}"
    )
    print(
        f"  bnd  | BCE: {metrics['bnd_bce']:.4f} "
        f" F1: {metrics['bnd_f1']:.4f} "
        f" P: {metrics['bnd_precision']:.4f} "
        f" R: {metrics['bnd_recall']:.4f} "
        f" IoU: {metrics['bnd_iou']:.4f}"
    )
    print(f"  vis  | MSE: {metrics['vis_mse']:.6f}  MAE: {metrics['vis_mae']:.6f}")


if __name__ == "__main__":
    main()
