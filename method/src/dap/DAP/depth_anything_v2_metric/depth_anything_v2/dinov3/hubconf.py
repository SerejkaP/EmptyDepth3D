# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This software may be used and distributed in accordance with
# the terms of the DINOv3 License Agreement.

# EmptyDepth3D uses only ViT-L/16. Skip imports of unrelated downstream tasks.
from dinov3.hub.backbones import dinov3_vitl16

dependencies = ["torch", "numpy"]
