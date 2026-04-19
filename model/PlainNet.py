"""ImageNet-style PlainNet: 7x7 stem, max pooling, four stages (depths 18/34/50/…).

For CIFAR (3x3 stem, three stages, depth ``6n+2``), set ``backbone_preset`` to
``\"cifar10\"`` in ``net.config`` and use ``cifar_models.CifarPlainNet`` instead.
"""

import torch.nn as nn


class PlainNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):
        super(PlainNet, self).__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride = 2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        layers_list = []
        layers_list.append(block(self.in_channels, planes, stride, residual=False))
        self.in_channels = planes * block.expansion
        for _ in range(1, blocks):
            layers_list.append(block(self.in_channels, planes, residual=False))
        return nn.Sequential(*layers_list)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

