# Предварительно нужно обучить SceneDAP головы occ/bnd/vis через train_heads.py,
# затем запустить этот скрипт с сохранёнными весами.
#
# python structured3d_train/train_adapter.py \
#     --data_root datasets/Structured3D \
#     --weights   checkpoints/scene_dap/last.pth \
#     --out_dir   checkpoints/scene_dap_adapter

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
DAP_DIR = os.path.join(ROOT_DIR, "DAP")

sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, DAP_DIR)

from scene_dap import SceneDAP
from dataset import Structured3DAdapterDataset, IMAGENET_MEAN, IMAGENET_STD


def silog_loss(
    pred: torch.Tensor,
    gt: torch.Tensor,
    valid_mask: torch.Tensor,
    lam: float = 0.85,
) -> torch.Tensor:
    """Scale-Invariant Log loss для регрессии глубины на валидных пикселях.
    Инвариантен к общему масштабу: не штрафует за глобальный сдвиг.
    """
    pred_v = pred[valid_mask].clamp(min=1e-4)
    gt_v = gt[valid_mask].clamp(min=1e-4)
    d = torch.log(pred_v) - torch.log(gt_v)
    return d.pow(2).mean() - lam * d.mean().pow(2)


def depth_smoothness(
    depth: torch.Tensor,
    occ: torch.Tensor,
    alpha: float = 10.0,
) -> torch.Tensor:
    """Penalize empty-depth differences less where input occlusion is high.

    A hidden surface can still be smooth. The effect of these weights was not
    evaluated separately in the thesis.
    """
    w = torch.exp(-alpha * occ)
    dx = (depth[:, :, :, 1:] - depth[:, :, :, :-1]).abs()
    dy = (depth[:, :, 1:, :] - depth[:, :, :-1, :]).abs()
    return (dx * w[:, :, :, 1:]).mean() + (dy * w[:, :, 1:, :]).mean()


# Веса компонент лосса
W_L1 = 1.0  # масштабно-чувствительный сигнал, критичен при случайной init
W_SMOOTH = 0.1


MAX_DEPTH_ADAPTER = 10.0  # глубина Structured3D: 2-6м, берём с запасом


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

    # Чекпоинты из train_heads.py хранят веса под ключом "model"
    if "model" in state:
        state = state["model"]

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
    print(f"Skipped {len(missing):4d} tensors (random init).")

    # Инициализируем empty_adapter.neck весами из core.depth_head.
    # Обе головы имеют одинаковую архитектуру DPTHead, что даёт адаптеру
    # осмысленное начальное состояние вместо случайной инициализации,
    # которая приводит к равномерному выходу и нулевому градиенту SiLog.
    neck_init = {}
    for k, v in model.state_dict().items():
        if not k.startswith("core.depth_head."):
            continue
        neck_key = k.replace("core.depth_head.", "empty_adapter.neck.", 1)
        if neck_key in own_state and own_state[neck_key].shape == v.shape:
            neck_init[neck_key] = v
    model.load_state_dict(neck_init, strict=False)
    print(f"Initialized {len(neck_init)} neck tensors from depth_head.")

    return model


def freeze_for_adapter(model: SceneDAP) -> None:
    """Заморозить всё кроме empty_adapter."""
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("empty_adapter")


def run_epoch(
    model: SceneDAP,
    loader: DataLoader,
    optimizer,
    scheduler,
    device: torch.device,
    train: bool,
) -> dict:
    if train:
        model.eval()
        model.empty_adapter.train()
    else:
        model.eval()
    use_amp = device.type == "cuda"

    sum_loss = sum_silog = sum_l1 = sum_smooth = 0.0
    sum_sq_err = 0.0
    sum_valid = 0

    with torch.enable_grad() if train else torch.no_grad():
        for batch in tqdm(loader, leave=False, desc="train" if train else "val "):
            rgb, _, _, _, gt_depth_empty, _ = (t.to(device) for t in batch)

            with torch.autocast(
                device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
            ):
                out = model(rgb)

            pred_depth_empty = out["pred_depth_empty"].float()  # (B, 1, H, W), метры
            pred_occ = out["pred_occ"].float()

            valid = gt_depth_empty > 0  # (B, 1, H, W), bool

            if valid.any():
                l_silog = silog_loss(pred_depth_empty, gt_depth_empty, valid)
                # L1 даёт масштабно-чувствительный градиент - критично при случайной
                # инициализации, когда SiLog быстро уходит в ноль
                l_l1 = F.l1_loss(pred_depth_empty[valid], gt_depth_empty[valid])
                err = pred_depth_empty[valid] - gt_depth_empty[valid]
                sum_sq_err += err.pow(2).sum().item()
                sum_valid += valid.sum().item()
            else:
                l_silog = pred_depth_empty.sum() * 0.0
                l_l1 = pred_depth_empty.sum() * 0.0

            l_smooth = depth_smoothness(pred_depth_empty, pred_occ.detach())

            loss = l_silog + W_L1 * l_l1 + W_SMOOTH * l_smooth

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()

            sum_loss += loss.item()
            sum_silog += l_silog.item()
            sum_l1 += l_l1.item()
            sum_smooth += l_smooth.item()

    n = len(loader)
    rmse = (sum_sq_err / sum_valid) ** 0.5 if sum_valid > 0 else float("nan")
    return {
        "loss": sum_loss / n,
        "silog": sum_silog / n,
        "l1": sum_l1 / n,
        "smooth": sum_smooth / n,
        "rmse": rmse,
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
    """Взиуализация RGB | pred_occ | GT depth_empty | Pred depth_empty."""
    model.eval()
    batch = next(iter(loader))
    n = min(max_samples, batch[0].shape[0])
    rgb, _, _, _, gt_depth_empty, _ = (t[:n].to(device) for t in batch)

    use_amp = device.type == "cuda"
    with torch.no_grad():
        with torch.autocast(
            device_type=device.type, dtype=torch.bfloat16, enabled=use_amp
        ):
            out = model(rgb)

    pred_occ = out["pred_occ"].float().cpu()
    pred_depth_empty = out["pred_depth_empty"].float().cpu()
    rgb_cpu = (rgb.float().cpu() * _VIZ_STD + _VIZ_MEAN).clamp(0, 1)
    gt_depth_empty = gt_depth_empty.cpu()

    depth_max = max(gt_depth_empty.max().item(), pred_depth_empty.max().item(), 1.0)

    col_labels = ["RGB", "Pred occ", "GT depth_empty", "Pred depth_empty"]
    cmaps = ["none", "Reds", "plasma", "plasma"]
    n_cols = len(col_labels)

    fig, axes = plt.subplots(n, n_cols, figsize=(n_cols * 3.0, n * 1.8), squeeze=False)

    for i in range(n):
        imgs = [
            rgb_cpu[i].permute(1, 2, 0).numpy(),
            pred_occ[i, 0].numpy(),
            gt_depth_empty[i, 0].numpy() / depth_max,
            pred_depth_empty[i, 0].numpy() / depth_max,
        ]
        for j, (img, cmap) in enumerate(zip(imgs, cmaps)):
            ax = axes[i, j]
            ax.imshow(img, cmap=None if cmap == "none" else cmap, vmin=0, vmax=1)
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
        description="Train SceneDAP empty_adapter on Structured3D"
    )
    parser.add_argument("--data_root", required=True)
    parser.add_argument(
        "--weights",
        default="checkpoints/scene_dap/best.pth",
        help="Чекпоинт с обученными occ/bnd/vis головами (из train_heads.py)",
    )
    parser.add_argument("--out_dir", default="checkpoints/scene_dap_adapter")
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
        help="Количество сцен (последних) для валидации",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--quick_test",
        action="store_true",
        help="Smoke-run: 100 train / 25 val сцен, 4 эпохи, batch=2",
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

    train_ds = Structured3DAdapterDataset(
        cfg.data_root,
        train_scenes,
        cfg.furnishing,
        is_training=True,
        color_augmentation=True,
        LR_flip_augmentation=True,
        yaw_rotation_augmentation=True,
    )
    val_ds = Structured3DAdapterDataset(cfg.data_root, val_scenes, cfg.furnishing)
    print(f"Samples — train: {len(train_ds)}, val: {len(val_ds)}")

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
    freeze_for_adapter(model)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable params: {sum(p.numel() for p in trainable):,}")
    print(f"core.max_depth = {model.core.max_depth}")

    optimizer = AdamW(trainable, lr=cfg.lr, weight_decay=1e-4)
    scheduler = OneCycleLR(
        optimizer,
        max_lr=cfg.lr,
        steps_per_epoch=len(train_loader),
        epochs=cfg.epochs,
        pct_start=0.05,
    )

    best_val_loss = float("inf")
    viz_interval = max(1, cfg.epochs // 4)

    for epoch in range(1, cfg.epochs + 1):
        tr = run_epoch(model, train_loader, optimizer, scheduler, device, train=True)
        vl = run_epoch(model, val_loader, optimizer, scheduler, device, train=False)

        print(
            f"Epoch {epoch:02d}/{cfg.epochs} | "
            f"train loss={tr['loss']:.4f} "
            f"(silog={tr['silog']:.4f} l1={tr['l1']:.4f} smooth={tr['smooth']:.4f}) "
            f"rmse={tr['rmse']:.4f}m | "
            f"val   loss={vl['loss']:.4f} "
            f"(silog={vl['silog']:.4f} l1={vl['l1']:.4f} smooth={vl['smooth']:.4f}) "
            f"rmse={vl['rmse']:.4f}m"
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

        if epoch % viz_interval == 0 or epoch == cfg.epochs:
            visualize_predictions(
                model,
                val_loader,
                device,
                save_path=os.path.join(viz_dir, f"epoch_{epoch:02d}.png"),
            )


if __name__ == "__main__":
    main()
