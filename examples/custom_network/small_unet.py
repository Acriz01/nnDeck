"""A small U-Net to try "Import network" with. Works for 2D images.

What nnDeck needs from a network:
* a class based on torch.nn.Module,
* constructor arguments for the input and output channels (in_channels / num_classes and
  similar names are recognised), and defaults for everything else,
* raw scores as output, in the size of the input. No sigmoid, no softmax: nnU-Net's loss
  applies it. If the network returns several outputs, the first one is used.
"""
import torch
from torch import nn


def block(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.InstanceNorm2d(b, affine=True), nn.LeakyReLU(inplace=True),
                         nn.Conv2d(b, b, 3, padding=1), nn.InstanceNorm2d(b, affine=True), nn.LeakyReLU(inplace=True))


class SmallUNet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, width: int = 24, depth: int = 4):
        super().__init__()
        sizes = [width * 2 ** i for i in range(depth)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([in_channels, *sizes], sizes))
        self.up = nn.ModuleList(nn.ConvTranspose2d(b, a, 2, stride=2) for a, b in zip(sizes, sizes[1:]))
        self.join = nn.ModuleList(block(2 * a, a) for a in sizes[:-1])
        self.pool = nn.MaxPool2d(2)
        self.head = nn.Conv2d(width, num_classes, 1)

    def forward(self, x):
        keep = []
        for i, step in enumerate(self.down):
            x = step(x if i == 0 else self.pool(x))
            keep.append(x)
        for i in reversed(range(len(self.up))):
            x = self.join[i](torch.cat([self.up[i](x), keep[i]], 1))
        return self.head(x)
