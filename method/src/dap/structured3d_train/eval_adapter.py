# Evaluate SceneDAP empty_adapter on the Structured3D validation split.
# The val split matches train_adapter.py: all_scenes[-val_scenes:] (default 300).
#
# python structured3d_train/eval_adapter.py \
#     --data_root datasets/Structured3D \
#     --weights   checkpoints/scene_dap_adapter/best.pth \
#     --out_dir   checkpoints/scene_dap_adapter_eval

import os
import sys
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from argparse import Namespace
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm


TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TRAIN_DIR)
DAP_DIR = os.path.join(ROOT_DIR, "DAP")

sys.path.insert(0, TRAIN_DIR)
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, DAP_DIR)

from scene_dap import SceneDAP
from dataset import Structured3DAdapterDataset, IMAGENET_MEAN, IMAGENET_STD


MAX_DEPTH_ADAPTER = 10.0


def build_model(weights_path: str, device: torch.device) -> SceneDAP:
    args = Namespace(
        midas_model_type="vitl",
        fine_tune_type="none",
        min_depth=0.001,
        max_depth=MAX_DEPTH_ADAPTER,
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

    sum_silog = sum_l1 = sum_abs_rel = 0.0
    sum_sq_err = sum_d1 = sum_d2 = sum_d3 = 0.0
    n_batches = n_valid = 0

    with torch.no_grad():
        for batch in tqdm(loader, desc="eval", leave=False):
            rgb, _, _, _, gt_depth_empty, _ = (t.to(device) for t in batch)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
                out = model(rgb)

            pred = out["pred_depth_empty"].float()
            valid = gt_depth_empty > 0

            if valid.any():
                pred_v = pred[valid].clamp(min=1e-4)
                gt_v = gt_depth_empty[valid].clamp(min=1e-4)

                d = torch.log(pred_v) - torch.log(gt_v)
                sum_silog += (d.pow(2).mean() - 0.85 * d.mean().pow(2)).item()
                sum_l1 += (pred_v - gt_v).abs().mean().item()
                sum_sq_err += (pred_v - gt_v).pow(2).sum().item()
                sum_abs_rel += ((pred_v - gt_v).abs() / gt_v).mean().item()

                ratio = torch.max(pred_v / gt_v, gt_v / pred_v)
                sum_d1 += (ratio < 1.25).float().mean().item()
                sum_d2 += (ratio < 1.25 ** 2).float().mean().item()
                sum_d3 += (ratio < 1.25 ** 3).float().mean().item()

                n_valid += valid.sum().item()

            n_batches += 1

    n = max(n_batches, 1)
    rmse = (sum_sq_err / n_valid) ** 0.5 if n_valid > 0 else float("nan")

    return {
        "silog": sum_silog / n,
        "l1": sum_l1 / n,
        "rmse": rmse,
        "abs_rel": sum_abs_rel / n,
        "d1": sum_d1 / n,
        "d2": sum_d2 / n,
        "d3": sum_d3 / n,
    }


_VIZ_MEAN = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
_VIZ_STD = torch.tensor(IMAGENET_STD).view(3, 1, 1)


def _load_depth_m(path: str) -> np.ndarray:
    return np.array(Image.open(path), dtype=np.uint16).astype(np.float32) / 1000.0


def visualize_predictions(
    model: SceneDAP,
    dataset: Structured3DAdapterDataset,
    device: torch.device,
    save_path: str,
    max_samples: int = 4,
) -> None:
    """5 columns: RGB GT | GT Depth | Pred Depth | GT Empty Depth | Pred Empty Depth.

    GT Depth (full scene with furniture) is not in the batch — loaded from disk.
    Pred Depth is auto-scaled because core.max_depth is hardcoded to 1.0 in DAP.
    GT Empty / Pred Empty share the same depth_max (same as train_adapter.py).
    """
    model.eval()
    n = min(max_samples, len(dataset))
    use_amp = device.type == "cuda"

    rgb_list, gt_depth_full_list, gt_empty_list = [], [], []

    for idx in range(n):
        sample = dataset[idx]
        rgb_list.append(sample[0])
        gt_empty_list.append(sample[4])

        pano_dir = dataset.samples[idx][0]
        gt_depth_full_list.append(_load_depth_m(os.path.join(pano_dir, "depth.png")))

    rgb = torch.stack(rgb_list).to(device)
    gt_depth_empty = torch.stack(gt_empty_list).to(device)

    with torch.no_grad():
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(rgb)

    pred_depth = out["pred_depth"].float().cpu()          # [0, core.max_depth=1.0]
    pred_depth_empty = out["pred_depth_empty"].float().cpu()
    rgb_cpu = (rgb.float().cpu() * _VIZ_STD + _VIZ_MEAN).clamp(0, 1)
    gt_depth_empty = gt_depth_empty.cpu()

    # GT and Pred empty share one scale (mirrors train_adapter.py)
    depth_max_empty = max(gt_depth_empty.max().item(), pred_depth_empty.max().item(), 1.0)

    col_labels = ["RGB GT", "GT Depth", "Pred Depth", "GT Empty Depth", "Pred Empty Depth"]
    n_cols = len(col_labels)

    fig, axes = plt.subplots(n, n_cols, figsize=(n_cols * 3.0, n * 1.8), squeeze=False)

    for i in range(n):
        gt_full = gt_depth_full_list[i]
        gt_full_max = max(float(gt_full.max()), 1.0)

        pred_d = pred_depth[i, 0].numpy()
        pred_d_max = max(float(pred_d.max()), 1e-6)

        imgs = [
            rgb_cpu[i].permute(1, 2, 0).numpy(),
            gt_full / gt_full_max,
            pred_d / pred_d_max,
            gt_depth_empty[i, 0].numpy() / depth_max_empty,
            pred_depth_empty[i, 0].numpy() / depth_max_empty,
        ]

        for j, img in enumerate(imgs):
            ax = axes[i, j]
            if j == 0:
                ax.imshow(img)
            else:
                ax.imshow(img, cmap="plasma", vmin=0, vmax=1)
            ax.axis("off")
            if i == 0:
                ax.set_title(col_labels[j], fontsize=9, pad=3)

        # Range annotation for auto-scaled columns (GT Depth and Pred Depth)
        h = gt_full.shape[0]
        # axes[i, 1].text(
        #     5, h - 5, f"max={gt_full_max:.2f}m",
        #     fontsize=7, color="white", va="bottom",
        #     bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.5),
        # )
        # axes[i, 2].text(
        #     5, pred_d.shape[0] - 5, f"max={pred_d_max:.2f}m",
        #     fontsize=7, color="white", va="bottom",
        #     bbox=dict(boxstyle="round,pad=0.1", fc="black", alpha=0.5),
        # )

    plt.tight_layout(pad=0.4)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> viz saved: {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate SceneDAP empty_adapter on Structured3D"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--weights",
        default="checkpoints/scene_dap_adapter/best.pth",
        help="Checkpoint with trained empty_adapter (from train_adapter.py)",
    )
    parser.add_argument("--out_dir", default="checkpoints/scene_dap_adapter_eval")
    parser.add_argument("--furnishing", default="full", choices=["empty", "simple", "full"])
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--val_scenes",
        type=int,
        default=300,
        help="Number of last (sorted) scenes reserved for validation — must match train_adapter.py",
    )
    parser.add_argument("--max_viz_samples", type=int, default=4)
    parser.add_argument(
        "--quick_test",
        action="store_true",
        help="Smoke-run: same 25 val scenes as quick_test in train_adapter.py",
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

    val_ds = Structured3DAdapterDataset(cfg.data_root, val_scenes, cfg.furnishing)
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
    print(f"core.max_depth = {model.core.max_depth}  (hardcoded in DAP; pred_depth scale)")

    os.makedirs(cfg.out_dir, exist_ok=True)
    viz_path = os.path.join(cfg.out_dir, "eval_adapter.png")

    print("\n--- Визуализация ---")
    visualize_predictions(model, val_ds, device, viz_path, cfg.max_viz_samples)

    print("\n--- Метрики (пустая глубина) ---")
    metrics = evaluate(model, val_loader, device)

    print(
        f"  SiLog:   {metrics['silog']:.4f}\n"
        f"  L1:      {metrics['l1']:.4f} m\n"
        f"  RMSE:    {metrics['rmse']:.4f} m\n"
        f"  AbsRel:  {metrics['abs_rel']:.4f}\n"
        f"  δ<1.25:  {metrics['d1']:.4f}\n"
        f"  δ<1.25²: {metrics['d2']:.4f}\n"
        f"  δ<1.25³: {metrics['d3']:.4f}"
    )


if __name__ == "__main__":
    main()
