import re
import cv2


def nombres(chaine):
    return [float(v) for v in re.findall(r"[-+]?\d*\.?\d+", chaine)]


def construire_filtres(p):
    """p : dictionnaire {nom du filtre: 'paramètre=valeur'} réglé sur la validation."""
    s = nombres(p["Gaussien"])[0]
    k = int(nombres(p["Médian"])[0])
    c, e = nombres(p["Bilatéral"])
    h = nombres(p["NLM"])[0]
    return {
        "Gaussien": lambda im: cv2.GaussianBlur(im, (0, 0), s),
        "Médian": lambda im: cv2.medianBlur(im, k),
        "Bilatéral": lambda im: cv2.bilateralFilter(im, 9, c, e),
        "NLM": lambda im: cv2.fastNlMeansDenoising(
            im, None, h=h, templateWindowSize=7, searchWindowSize=21),
    }