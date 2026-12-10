"""Temel U-Net ve geliştirilmiş (dikkat kapılı) U-Net."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def blok(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class DikkatKapisi(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.x, self.g, self.psi = nn.Conv2d(c, c // 2, 1), nn.Conv2d(c, c // 2, 1), nn.Conv2d(c // 2, 1, 1)

    def forward(self, x, g):
        return x * torch.sigmoid(self.psi(F.relu(self.x(x) + self.g(g))))


class UNet(nn.Module):
    def __init__(self, giris, dikkat=False, c=16, sinif=3):
        super().__init__()
        self.e1, self.e2, self.e3 = blok(giris, c), blok(c, 2 * c), blok(2 * c, 4 * c)
        self.u2, self.u1 = nn.ConvTranspose2d(4 * c, 2 * c, 2, 2), nn.ConvTranspose2d(2 * c, c, 2, 2)
        self.d2, self.d1 = blok(4 * c, 2 * c), blok(2 * c, c)
        self.a2, self.a1 = (DikkatKapisi(2 * c), DikkatKapisi(c)) if dikkat else (None, None)
        self.duser, self.son = nn.Dropout2d(.3), nn.Conv2d(c, sinif, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        g = self.duser(self.e3(F.max_pool2d(e2, 2)))
        g = self.u2(g)
        g = self.d2(torch.cat([self.a2(e2, g) if self.a2 else e2, g], 1))
        g = self.u1(g)
        return self.son(self.d1(torch.cat([self.a1(e1, g) if self.a1 else e1, g], 1)))


def odak_dice(z, y, w):
    """Odaklı kayıp + Dice; deniz (255) dışarıda."""
    m = y != 255
    log = F.log_softmax(z, 1).permute(0, 2, 3, 1)[m]
    h = y[m]
    ce = F.nll_loss(log, h, weight=w, reduction="none")
    odak = ((1 - log.gather(1, h[:, None])[:, 0].exp()) ** 2 * ce).mean()
    p, o = log.exp(), F.one_hot(h, 3).float()
    dice = 1 - ((2 * (p * o).sum(0) + 1) / (p.sum(0) + o.sum(0) + 1)).mean()
    return odak + dice


class FizikUNet(nn.Module):
    """Son giriş kanalı: hedef ay yağışı eğitim ortalaması sayılınca beklenen SPI-3 (klim_z).
    Çıktı = klim_z'den öğrenilen sınıf eğilimi + U-Net düzeltmesi (sıfırdan başlar)."""
    def __init__(self, giris, dikkat=False, duzeltme=True):
        super().__init__()
        self.unet = UNet(giris, dikkat) if duzeltme else None
        if self.unet: nn.init.zeros_(self.unet.son.weight); nn.init.zeros_(self.unet.son.bias)
        self.egim, self.kayma = nn.Parameter(torch.tensor([3., 3.])), nn.Parameter(torch.zeros(2))

    def forward(self, x):
        z = x[:, -1]
        t = torch.stack([self.egim[0] * (-1 - z) + self.kayma[0], torch.zeros_like(z), self.egim[1] * (z - 1) + self.kayma[1]], 1)
        return t + self.unet(x) if self.unet else t
