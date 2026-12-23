import torch
from torch import nn


def norm(n):
    g = min(8, n)
    while n % g:
        g -= 1
    return nn.GroupNorm(g, n)


class Block(nn.Module):
    def __init__(self, a, b, drop):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(a, b, 3, padding=1, bias=False),
            norm(b),
            nn.ReLU(),
            nn.Conv2d(b, b, 3, padding=1, bias=False),
            norm(b),
            nn.ReLU(),
            nn.Dropout2d(drop),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, channels=5, base=64, dropout=0.1):
        super().__init__()
        sizes = [base * 2**i for i in range(5)]
        self.enc = nn.ModuleList(
            [Block(channels, sizes[0], 0)]
            + [
                Block(sizes[i - 1], sizes[i], dropout if i >= 3 else 0)
                for i in range(1, 5)
            ]
        )
        self.up = nn.ModuleList(
            [nn.ConvTranspose2d(sizes[i], sizes[i - 1], 2, 2) for i in range(4, 0, -1)]
        )
        self.dec = nn.ModuleList(
            [
                Block(sizes[i], sizes[i - 1], dropout if i >= 3 else 0)
                for i in range(4, 0, -1)
            ]
        )
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        hs = []
        for i, e in enumerate(self.enc):
            if i:
                x = nn.functional.max_pool2d(x, 2)
            x = e(x)
            hs.append(x)
        for i, (u, d) in enumerate(zip(self.up, self.dec)):
            x = d(torch.cat([u(x), hs[3 - i]], dim=1))
        return self.out(x)


def loss_fn(z, y, m, dice_weight=0.5):
    z = z.float()
    y = y.float()
    m = m.float()
    bce = (
        nn.functional.binary_cross_entropy_with_logits(z, y, reduction="none") * m
    ).sum() / m.sum().clamp_min(1)
    p = z.sigmoid() * m
    t = y * m
    dice = 1 - (2 * (p * t).sum() + 1) / (p.sum() + t.sum() + 1)
    return bce + dice_weight * dice
