import numpy as np
import torch
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def ajouter_bruit_gaussien(img, sigma, graine=0):
    rng = np.random.default_rng(graine)
    bruit = rng.normal(0, sigma, img.shape)
    return np.clip(np.round(img + bruit), 0, 255).astype(np.uint8)


def bruit_poivre_sel(img, densite, graine=0):
    rng = np.random.default_rng(graine)
    out = img.copy()
    masque = rng.random(img.shape)
    out[masque < densite / 2] = 0
    out[(masque >= densite / 2) & (masque < densite)] = 255
    return out


def restaurer(modele, img):
    """Passe une image 2D uint8 dans le réseau (dimensions complétées à un multiple de 4)."""
    h, w = img.shape
    x = np.pad(img, ((0, (-h) % 4), (0, (-w) % 4)), mode="reflect")
    t = torch.from_numpy(x).float().div(255)[None, None]
    with torch.no_grad():
        sortie = modele(t).clamp(0, 1)[0, 0].numpy() * 255
    return np.round(sortie[:h, :w]).astype(np.uint8)


def psnr(propre, restauree):
    return peak_signal_noise_ratio(propre, restauree, data_range=255)


def ssim(propre, restauree):
    return structural_similarity(propre, restauree, data_range=255)