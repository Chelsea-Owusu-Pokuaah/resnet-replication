"""CIFAR-style PlainNet / ResNet (He et al. CVPR 2016 style for small images).

Architecture: initial 3x3 conv (stride 1), three stages at 32x16 / 16x8 / 8x8 with
``n`` residual (or plain) blocks each. Total depth is **6n + 2** (only BasicBlock).

For ImageNet-style 7x7 stem and four stages (depths 18, 34, 50, …), set
``backbone_preset`` to ``\"imagenet\"`` in ``net.config`` and use ``PlainNet`` /
``Resnet`` modules instead.
"""

from __future__ import annotations

import torch.nn as nn


class CifarResNet(nn.Module):
    """ResNet for CIFAR with 3x3 stem and three stages (``n`` blocks per stage)."""

    def __init__(self, block, blocks_per_stage: int, num_classes: int = 10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 16, blocks_per_stage, stride=1, residual=True)
        self.layer2 = self._make_layer(block, 32, blocks_per_stage, stride=2, residual=True)
        self.layer3 = self._make_layer(block, 64, blocks_per_stage, stride=2, residual=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)

    def _make_layer(
        self,
        block: type,
        planes: int,
        num_blocks: int,
        stride: int,
        *,
        residual: bool,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers_list: list[nn.Module] = []
        for s in strides:
            layers_list.append(
                block(self.in_channels, planes, s, residual=residual)
            )
            self.in_channels = planes * block.expansion
        return nn.Sequential(*layers_list)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


class CifarPlainNet(nn.Module):
    """Plain (non-residual) network matching ``CifarResNet`` stage layout."""

    def __init__(self, block, blocks_per_stage: int, num_classes: int = 10):
        super().__init__()
        self.in_channels = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make_layer(block, 16, blocks_per_stage, stride=1, residual=False)
        self.layer2 = self._make_layer(block, 32, blocks_per_stage, stride=2, residual=False)
        self.layer3 = self._make_layer(block, 64, blocks_per_stage, stride=2, residual=False)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)

    def _make_layer(
        self,
        block: type,
        planes: int,
        num_blocks: int,
        stride: int,
        *,
        residual: bool,
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers_list: list[nn.Module] = []
        for s in strides:
            layers_list.append(
                block(self.in_channels, planes, s, residual=residual)
            )
            self.in_channels = planes * block.expansion
        return nn.Sequential(*layers_list)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


def cifar_depth_to_blocks_per_stage(total_depth: int) -> int:
    """Return ``n`` (blocks per stage) for depth ``6n + 2``."""
    if (total_depth - 2) % 6 != 0:
        raise ValueError(
            f"CIFAR-style depth must be 6n+2 (e.g. 20, 32, 110), got {total_depth}"
        )
    n = (total_depth - 2) // 6
    if n < 1:
        raise ValueError(f"Need at least one block per stage; depth {total_depth} is too small")
    return n
