import torch
import torch.nn as nn

import torch.nn.functional as F

from DAP.networks.dap import DAP
from DAP.depth_anything_v2_metric.depth_anything_v2.dpt import DPTHead


MODEL_CONFIGS = {
    "vits": {"features": 64, "out_channels": [48, 96, 192, 384]},
    "vitb": {"features": 128, "out_channels": [96, 192, 384, 768]},
    "vitl": {"features": 256, "out_channels": [256, 512, 1024, 1024]},
    "vitg": {"features": 384, "out_channels": [1536, 1536, 1536, 1536]},
}


# class NormalsHead(DPTHead):
#     def __init__(
#         self,
#         in_channels,
#         features=256,
#         use_bn=False,
#         out_channels=None,
#         use_clstoken=False,
#     ):
#         if out_channels is None:
#             out_channels = [256, 512, 1024, 1024]
#         super().__init__(in_channels, features, use_bn, out_channels, use_clstoken)
#         # Заменяем sigmoid(1ch) на tanh(3ch)
#         self.scratch.output_conv2 = nn.Sequential(
#             nn.Conv2d(features // 2, 32, kernel_size=3, stride=1, padding=1),
#             nn.ReLU(True),
#             nn.Conv2d(32, 3, kernel_size=1),
#             nn.Tanh(),
#         )


class DPTNeck(DPTHead):
    """DPTHead без финального output_conv2.
    Возвращает промежуточный feature map (B, features//2, H, W) вместо (B, 1, H, W).
    """

    def __init__(
        self,
        in_channels,
        features=256,
        use_bn=False,
        out_channels=None,
        use_clstoken=False,
    ):
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]
        super().__init__(in_channels, features, use_bn, out_channels, use_clstoken)
        # Identity вместо финального conv+sigmoid — выходят сырые фичи
        self.scratch.output_conv2 = nn.Identity()


class EmptyDepthAdapter(nn.Module):
    """Адаптер для предсказания глубины пустой сцены"""

    def __init__(
        self,
        in_channels,
        features=256,
        use_bn=False,
        out_channels=None,
        use_clstoken=False,
    ):
        if out_channels is None:
            out_channels = [256, 512, 1024, 1024]
        super().__init__()
        self.neck = DPTNeck(in_channels, features, use_bn, out_channels, use_clstoken)

        # features//2 DPT-фичей + depth(1) + occ(1) + bnd(1) + vis(1)
        in_ch = features // 2 + 4
        head_ch = 32

        self.depth_conv = nn.Sequential(
            nn.Conv2d(in_ch, head_ch, kernel_size=3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(head_ch, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        # self.conf_conv = nn.Sequential(
        #     nn.Conv2d(in_ch, head_ch, kernel_size=3, padding=1),
        #     nn.ReLU(True),
        #     nn.Conv2d(head_ch, 1, kernel_size=1),
        #     nn.Sigmoid(),
        # )

    def forward(
        self,
        backbone_features,
        patch_h,
        patch_w,
        patch_size,
        pred_depth,  # глубина с мебелью
        pred_occ,  # карта окклюдеров
        pred_bnd=None,  # границы объектов
        pred_vis=None,  # достоверность пикселей
        max_depth=1.0,
    ):
        feats = self.neck(backbone_features, patch_h, patch_w, patch_size)

        depth_norm = pred_depth / (max_depth + 1e-6)

        # Нули если не переданы
        if pred_bnd is None:
            pred_bnd = torch.zeros_like(pred_occ)
        if pred_vis is None:
            pred_vis = torch.zeros_like(pred_occ)

        x = torch.cat([feats, depth_norm, pred_occ, pred_bnd, pred_vis], dim=1)
        depth = self.depth_conv(x) * max_depth
        # conf = self.conf_conv(x)

        return depth  # , conf


class SceneDAP(DAP):

    def __init__(self, args):
        super().__init__(args)

        cfg = MODEL_CONFIGS[args.midas_model_type]
        embed_dim = self.core.pretrained.embed_dim

        # вероятность окклюдера (объект, перекрывающий что-то за собой)
        self.occ_head = DPTHead(
            in_channels=embed_dim,
            features=cfg["features"],
            use_bn=False,
            out_channels=cfg["out_channels"],
            use_clstoken=False,
        )

        # вероятность границы (разрыва глубины, края объектов)
        self.bnd_head = DPTHead(
            in_channels=embed_dim,
            features=cfg["features"],
            use_bn=False,
            out_channels=cfg["out_channels"],
            use_clstoken=False,
        )

        # доверие к пикселю, что нет артефактов
        self.vis_head = DPTHead(
            in_channels=embed_dim,
            features=cfg["features"],
            use_bn=False,
            out_channels=cfg["out_channels"],
            use_clstoken=False,
        )

        # # нормали поверхности (на потом)
        # self.normals_head = NormalsHead(
        #     in_channels=embed_dim,
        #     features=cfg["features"],
        #     use_bn=False,
        #     out_channels=cfg["out_channels"],
        #     use_clstoken=False,
        # )

        # Использует фичи бэкбона + pred_occ/bnd/vis как контекст
        self.empty_adapter = EmptyDepthAdapter(
            in_channels=embed_dim,
            features=cfg["features"],
            use_bn=False,
            out_channels=cfg["out_channels"],
            use_clstoken=False,
        )

    @torch.no_grad()
    def infer_image(self, raw_image, input_size=518):
        image, (h, w) = self.image2tensor(raw_image, input_size)

        preds = self.forward(image)
        depth = preds["pred_depth"]
        occ = preds["pred_occ"]
        empty_depth = preds["pred_depth_empty"]

        depth = F.interpolate(depth, (h, w), mode="bilinear", align_corners=True)[0, 0]
        occ = F.interpolate(occ, (h, w), mode="bilinear", align_corners=True)[0, 0]
        empty_depth = F.interpolate(
            empty_depth, (h, w), mode="bilinear", align_corners=True
        )[0, 0]

        return depth.cpu().numpy(), empty_depth.cpu().numpy(), occ.cpu().numpy()

    def forward(self, image: torch.Tensor) -> dict:
        if image.dim() == 3:
            image = image.unsqueeze(0)

        core = self.core
        patch_size = core.patch_size
        patch_h = image.shape[-2] // patch_size
        patch_w = image.shape[-1] // patch_size

        features = core.pretrained.get_intermediate_layers(
            image,
            core.intermediate_layer_idx[core.encoder],
            return_class_token=True,
        )

        depth = core.depth_head(features, patch_h, patch_w, patch_size) * core.max_depth
        depth = depth.clamp(min=0)

        mask = core.mask_head(features, patch_h, patch_w, patch_size)

        m_occ = self.occ_head(features, patch_h, patch_w, patch_size)
        m_bnd = self.bnd_head(features, patch_h, patch_w, patch_size)
        m_vis = self.vis_head(features, patch_h, patch_w, patch_size)

        # normals_raw = self.normals_head(features, patch_h, patch_w, patch_size)
        # normals = F.normalize(normals_raw, dim=1)

        # Адаптер пустой сцены: все входы через detach(),
        # чтобы градиенты адаптера не текли в основные головы и наоборот
        depth_empty = self.empty_adapter(
            features,
            patch_h,
            patch_w,
            patch_size,
            pred_depth=depth.detach(),
            pred_occ=m_occ.detach(),
            pred_bnd=m_bnd.detach(),
            pred_vis=m_vis.detach(),
            max_depth=self.max_depth,
        )

        return {
            "pred_depth": depth,  # [B, 1, H, W], метры
            "pred_mask": mask,  # [B, 1, H, W], [0, 1]
            "pred_occ": m_occ,  # [B, 1, H, W], вероятность окклюдера
            "pred_bnd": m_bnd,  # [B, 1, H, W], вероятность границы
            "pred_vis": m_vis,  # [B, 1, H, W], доверие к пикселю
            # "pred_normals":   normals, # [B, 3, H, W], нормали (фаза 3)
            "pred_depth_empty": depth_empty,  # [B, 1, H, W], глубина пустой сцены
            # "pred_empty_conf": empty_conf,  # [B, 1, H, W], уверенность в depth_empty
        }
