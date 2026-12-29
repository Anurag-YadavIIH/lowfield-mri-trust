"""The U-Net used alone and inside every cascade of the unrolled network."""

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    def __init__(self, inputs: int, outputs: int):
        super().__init__(
            nn.Conv2d(inputs, outputs, 3, padding=1, bias=False),
            nn.InstanceNorm2d(outputs),
            nn.LeakyReLU(0.2),
            nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
            nn.InstanceNorm2d(outputs),
            nn.LeakyReLU(0.2),
        )


class UpBlock(nn.Sequential):
    def __init__(self, inputs: int, outputs: int):
        super().__init__(
            nn.ConvTranspose2d(inputs, outputs, 2, stride=2, bias=False),
            nn.InstanceNorm2d(outputs),
            nn.LeakyReLU(0.2),
        )


class UNet(nn.Module):
    """Two real channels in, two out. The last layer starts at zero, so an
    untrained network predicts no correction."""

    def __init__(self, channels: int, pools: int):
        super().__init__()
        widths = [channels * 2**i for i in range(pools + 1)]
        self.down = nn.ModuleList(
            ConvBlock(a, b) for a, b in zip([2, *widths[:-2]], widths[:-1], strict=True)
        )
        self.bottom = ConvBlock(widths[-2], widths[-1])
        self.up = nn.ModuleList(UpBlock(2 * w, w) for w in reversed(widths[:-1]))
        self.merge = nn.ModuleList(ConvBlock(2 * w, w) for w in reversed(widths[:-1]))
        self.last = nn.Conv2d(channels, 2, 1)
        nn.init.zeros_(self.last.weight)
        nn.init.zeros_(self.last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.down:
            x = block(x)
            skips.append(x)
            x = nn.functional.avg_pool2d(x, 2)
        x = self.bottom(x)
        for up, merge in zip(self.up, self.merge, strict=True):
            x = merge(torch.cat([up(x), skips.pop()], 1))
        return self.last(x)


class ComplexCorrection(nn.Module):
    """Run a U-Net on a complex image and return a complex correction.

    The input is normalised per image and the correction is scaled back. Only the
    U-Net itself may run in half precision.
    """

    def __init__(self, channels: int, pools: int, amp: bool):
        super().__init__()
        self.net = UNet(channels, pools)
        self.amp = amp

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = torch.view_as_real(image).permute(0, 3, 1, 2)
        mean = x.mean((2, 3), keepdim=True)
        std = x.std((1, 2, 3), keepdim=True).clamp_min(1e-6)
        with torch.autocast(image.device.type, enabled=self.amp and image.is_cuda):
            y = self.net((x - mean) / std)
        y = (y.float() * std).permute(0, 2, 3, 1).contiguous()
        return torch.view_as_complex(y)
