import torch
import torch.nn as nn


def bloc(c_in, c_out):
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1), nn.ReLU(inplace=True))


class Autoencodeur(nn.Module):
    def __init__(self, residuel=False, c=32):
        super().__init__()
        self.residuel = residuel
        self.pool = nn.MaxPool2d(2)
        self.enc1 = bloc(1, c)
        self.enc2 = bloc(c, 2 * c)
        self.enc3 = bloc(2 * c, 4 * c)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.dec2 = bloc(2 * c, 2 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec1 = bloc(c, c)
        self.sortie = nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, y):
        h1 = self.enc1(y)
        h2 = self.enc2(self.pool(h1))
        h3 = self.enc3(self.pool(h2))
        d2 = self.dec2(self.up2(h3))
        d1 = self.dec1(self.up1(d2))
        out = self.sortie(d1)
        return y - out if self.residuel else out


class AutoencodeurSkip(nn.Module):
    def __init__(self, residuel=False, c=32):
        super().__init__()
        self.residuel = residuel
        self.pool = nn.MaxPool2d(2)
        self.enc1 = bloc(1, c)
        self.enc2 = bloc(c, 2 * c)
        self.enc3 = bloc(2 * c, 4 * c)
        self.up2 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.dec2 = bloc(4 * c, 2 * c)
        self.up1 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec1 = bloc(2 * c, c)
        self.sortie = nn.Conv2d(c, 1, 3, padding=1)

    def forward(self, y):
        h1 = self.enc1(y)
        h2 = self.enc2(self.pool(h1))
        h3 = self.enc3(self.pool(h2))
        d2 = self.dec2(torch.cat([self.up2(h3), h2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), h1], dim=1))
        out = self.sortie(d1)
        return y - out if self.residuel else out