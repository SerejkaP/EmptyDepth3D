# Для обучения используются semantic.png и depth.png датасета Structured3D:
# M_occ - пиксели семантических классов-окклюдеров (мебель, динамические объекты)
# M_bnd - пиксели на границах между различными семантическими регионами и резкими разрывами глубины (Canny + dilation)
# M_vis - карта достоверности пикселей в [0, 1], основанная на семантической группе (layout, occluder, uncertain, dynamic) и ослабленная на границах и разрыве глубины
#
# python structured3d_train/train_heads.py \
#     --data_root datasets/Structured3D \
#     --weights   weights/model.pth \
#     --out_dir   checkpoints/scene_dap

import os
import sys
import argparse
import random

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from argparse import Namespace
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.utils.data import DataLoader
from tqdm import tqdm


TRAIN_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(TRAIN_DIR)
DAP_DIR = os.path.join(ROOT_DIR, "DAP")  # для depth_anything_v2_metric/

sys.path.insert(0, ROOT_DIR)  # from scene_dap import SceneDAP
sys.path.insert(0, DAP_DIR)  # from depth_anything_v2_metric... (dap.py)

from scene_dap import SceneDAP
from dataset import Structured3DPanoDataset, IMAGENET_MEAN, IMAGENET_STD


# Loss для обучения
def weighted_bce(
    pred: torch.Tensor, gt: torch.Tensor, pos_weight: float
) -> torch.Tensor:
    # С весом, чтобы не было дисбаланса классов
    weight = torch.where(
        gt > 0.5, gt.new_full(gt.shape, pos_weight), torch.ones_like(gt)
    )
    return F.binary_cross_entropy(pred, gt, weight=weight)


# Создание модели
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

    if any(k.startswith("module.") for k in state.keys()):
        state = {k[len("module.") :]: v for k, v in state.items()}

    own_state = model.state_dict()

    if not (set(state.keys()) & set(own_state.keys())):
        print("WARNING: ни один ключ чекпоинта не совпал с моделью.")
        print(f"  Чекпоинт (первые 3): {list(state.keys())[:3]}")
        print(f"  Модель   (первые 3): {list(own_state.keys())[:3]}")

    to_load = {
        k: v
        for k, v in state.items()
        if k in own_state and own_state[k].shape == v.shape
    }
    missing = [k for k in own_state if k not in to_load]

    model.load_state_dict(to_load, strict=False)
    print(f"Loaded  {len(to_load):4d} tensors from checkpoint.")
    print(f"Skipped {len(missing):4d} tensors (new heads - random init).")
    return model


def freeze_pretrained(model: SceneDAP) -> None:
    # Обучаются только 3 новых головы, остальное - заморозить
    for name, param in model.named_parameters():
        is_new_head = any(
            name.startswith(p) for p in ("occ_head", "bnd_head", "vis_head")
        )
        param.requires_grad = is_new_head


# Взвешенный BCE для бинарных масок (~3 % позитивных пикселей)
POS_WEIGHT_OCC = 33.0  # (1 - 0.029) / 0.029 - только семантические окклюдеры
POS_WEIGHT_BND = 27.0  # (1 - 0.036) / 0.036 - sem + depth edges (~3.6 % пикселей)
# M_vis - мягкая регрессия, лосс MSE


# Обучение одной эпохи
def run_epoch(
    model: SceneDAP,
    loader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    train: bool,
) -> dict:
    if train:
        model.train()
    else:
        model.eval()

    use_amp = device.type == "cuda"

    sum_loss = sum_occ = sum_bnd = sum_vis = 0.0

    with torch.enable_grad() if train else torch.no_grad():
        for batch in tqdm(loader, leave=False, desc="train" if train else "val "):
            rgb, gt_occ, gt_bnd, gt_vis = (t.to(device) for t in batch)

            # forward в bf16; BCE вычисляется снаружи autocast (запрещён внутри)
            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                out = model(rgb)

            pred_occ = out["pred_occ"].float()  # (B, 1, H, W)
            pred_bnd = out["pred_bnd"].float()
            pred_vis = out["pred_vis"].float()

            l_occ = weighted_bce(pred_occ, gt_occ, POS_WEIGHT_OCC)
            l_bnd = weighted_bce(pred_bnd, gt_bnd, POS_WEIGHT_BND)
            # M_vis - мягкая карта достоверности
            # MSE вместо BCE
            l_vis = F.mse_loss(pred_vis, gt_vis)
            loss = l_occ + l_bnd + l_vis

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()

            sum_loss += loss.item()
            sum_occ += l_occ.item()
            sum_bnd += l_bnd.item()
            sum_vis += l_vis.item()

    n = len(loader)
    return {
        "loss": sum_loss / n,
        "occ": sum_occ / n,
        "bnd": sum_bnd / n,
        "vis": sum_vis / n,
    }


# Промежуточные визуализации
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
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
        ):
            out = model(rgb)  # forward в bf16

    pred_occ = out["pred_occ"].float().cpu()
    pred_bnd = out["pred_bnd"].float().cpu()
    pred_vis = out["pred_vis"].float().cpu()
    rgb_cpu = (rgb.float().cpu() * _VIZ_STD + _VIZ_MEAN).clamp(0, 1)
    gt_occ = gt_occ.cpu()
    gt_bnd = gt_bnd.cpu()
    gt_vis = gt_vis.cpu()

    col_labels = [
        "RGB",
        "GT occ",
        "Pred occ",
        "GT bnd",
        "Pred bnd",
        "GT vis",
        "Pred vis",
    ]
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
        cmaps = ["none", "Reds", "Reds", "Blues", "Blues", "Greens", "Greens"]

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


def main():
    parser = argparse.ArgumentParser(
        description="Train SceneDAP auxiliary heads on Structured3D"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--weights",
        default="weights/model.pth",
        help="Path to pretrained DAP model.pth (backbone + depth/mask heads)",
    )
    parser.add_argument("--out_dir", default="checkpoints/scene_dap")
    parser.add_argument(
        "--furnishing", default="full", choices=["empty", "simple", "full"]
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument(
        "--val_scenes",
        type=int,
        default=300,
        help="Number of last (sorted) scenes reserved for validation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick_test",
        action="store_true",
        help="Quick-run: 20 train / 5 val scenes, 4 epochs, batch=2",
    )
    cfg = parser.parse_args()

    if cfg.quick_test:
        cfg.epochs = 4
        cfg.batch_size = 2
        cfg.num_workers = 2

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    os.makedirs(cfg.out_dir, exist_ok=True)
    viz_dir = os.path.join(cfg.out_dir, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # TF32 - Оптимизация для 5070ti
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    all_scenes = sorted(
        d
        for d in os.listdir(cfg.data_root)
        if d.startswith("scene_") and os.path.isdir(os.path.join(cfg.data_root, d))
    )
    if cfg.quick_test:
        train_scenes = all_scenes[:100]
        val_scenes = all_scenes[100:125]
    else:
        val_scenes = all_scenes[-cfg.val_scenes :]
        train_scenes = all_scenes[: -cfg.val_scenes]
    print(f"Scenes  — train: {len(train_scenes)}, val: {len(val_scenes)}")

    train_ds = Structured3DPanoDataset(
        cfg.data_root,
        train_scenes,
        cfg.furnishing,
        color_augmentation=True,
        LR_flip_augmentation=True,
        yaw_rotation_augmentation=True,
    )
    val_ds = Structured3DPanoDataset(cfg.data_root, val_scenes, cfg.furnishing)
    print(f"Samples - train: {len(train_ds)}, val: {len(val_ds)}")

    train_loader = DataLoader(
        train_ds,
        cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
    )

    model = build_model(cfg.weights, device)
    freeze_pretrained(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,}")

    optimizer = AdamW(trainable, lr=cfg.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=cfg.lr,
        steps_per_epoch=len(train_loader),
        epochs=cfg.epochs,
        pct_start=0.05,  # 5% warm-up
    )

    best_val_loss = float("inf")
    # Визуализация каждые 25% эпох
    viz_interval = max(1, cfg.epochs // 4)

    for epoch in range(1, cfg.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, scheduler, device, train=True)
        vl = run_epoch(model, val_loader, optimizer, scheduler, device, train=False)

        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | "
            f"train {tr['loss']:.4f} "
            f"(occ={tr['occ']:.4f} bnd={tr['bnd']:.4f} vis={tr['vis']:.4f}) | "
            f"val   {vl['loss']:.4f} "
            f"(occ={vl['occ']:.4f} bnd={vl['bnd']:.4f} vis={vl['vis']:.4f})"
        )

        ckpt = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "val_loss": vl["loss"],
            "cfg": vars(cfg),
        }
        torch.save(ckpt, os.path.join(cfg.out_dir, "last.pth"))

        if vl["loss"] < best_val_loss:
            best_val_loss = vl["loss"]
            torch.save(ckpt, os.path.join(cfg.out_dir, "best.pth"))
            print(f"  -> best val loss: {best_val_loss:.4f}")

        # Визуализация на каждой 25%-отметке и в последнюю эпоху
        if epoch % viz_interval == 0 or epoch == cfg.epochs:
            visualize_predictions(
                model,
                val_loader,
                device,
                save_path=os.path.join(viz_dir, f"epoch_{epoch:02d}.png"),
            )


if __name__ == "__main__":
    main()
