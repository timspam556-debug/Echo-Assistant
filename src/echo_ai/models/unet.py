import torch
from torch import nn
from torch.nn import functional as F


class DoubleConv(nn.Module):
    """Две свёртки с активацией ReLU после каждой."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
            ),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.layers(x)


class Down(nn.Module):
    """Уменьшение размера вдвое и извлечение признаков."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.MaxPool2d(kernel_size=2),
            DoubleConv(in_channels, out_channels),
        )

    def forward(self, x):
        return self.layers(x)


class Up(nn.Module):
    """Увеличение размера и объединение с признаками энкодера."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2,
        )
        self.conv = DoubleConv(out_channels * 2, out_channels)

    def forward(self, x, skip):
        x = self.up(x)
        # После pooling нечётный размер теряет один пиксель.
        diff_y = skip.size(2) - x.size(2)
        diff_x = skip.size(3) - x.size(3)
        x = F.pad(x, [
            diff_x // 2, diff_x - diff_x // 2,
            diff_y // 2, diff_y - diff_y // 2,
        ])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """2D U-Net для сегментации полости левого желудочка.

    Вход: [batch, in_channels, height, width], height и width >= 16.
    Выход: логиты [batch, out_channels, height, width].
    Для бинарной сегментации используйте BCEWithLogitsLoss;
    torch.sigmoid преобразует логиты в вероятности при предсказании.
    """

    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 1,
        base_channels: int = 32,
    ):
        super().__init__()
        if min(in_channels, out_channels, base_channels) < 1:
            raise ValueError("Число каналов должно быть положительным.")
        self.in_channels = in_channels
        c = base_channels

        self.inc = DoubleConv(in_channels, c)
        self.down1 = Down(c, c * 2)
        self.down2 = Down(c * 2, c * 4)
        self.down3 = Down(c * 4, c * 8)
        self.down4 = Down(c * 8, c * 16)

        self.up1 = Up(c * 16, c * 8)
        self.up2 = Up(c * 8, c * 4)
        self.up3 = Up(c * 4, c * 2)
        self.up4 = Up(c * 2, c)
        self.out = nn.Conv2d(c, out_channels, kernel_size=1)

    def forward(self, x):
        if x.ndim != 4:
            raise ValueError("Ожидается тензор [batch, channels, height, width].")
        if x.size(1) != self.in_channels:
            raise ValueError(f"Ожидается {self.in_channels} входных каналов.")
        if min(x.shape[-2:]) < 16:
            raise ValueError("Высота и ширина должны быть не меньше 16.")

        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.out(x)
