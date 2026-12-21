import json
import sys
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

RACINE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RACINE))

from src.classical_baseline import construire_filtres
from src.models import AutoencodeurSkip
from src.utils import (ajouter_bruit_gaussien, bruit_poivre_sel,
                       psnr, restaurer, ssim)

TAILLE_MAX = 512
REGLAGES = json.load(open(RACINE / "outputs/metrics/reglages_filtres.json", encoding="utf-8"))
MODELE = AutoencodeurSkip(residuel=True)
MODELE.load_state_dict(torch.load(RACINE / "outputs/checkpoints/aeskip_residuel.pt",
                                  map_location="cpu"))
MODELE.eval()


def traiter(image, type_bruit, sigma, densite):
    if image is None:
        return None, None, None, None, "Charge d'abord une image.", None

    img = image
    if img.ndim == 3:
        img = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2GRAY)
    h, w = img.shape
    if max(h, w) > TAILLE_MAX:
        f = TAILLE_MAX / max(h, w)
        img = cv2.resize(img, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
    img = img.astype(np.uint8)

    if type_bruit == "Gaussien":
        bruitee = ajouter_bruit_gaussien(img, sigma)
        cle = min(["10", "25", "50"], key=lambda k: abs(int(k) - sigma))
        note_reglage = f"filtres réglés pour σ = {cle} (le plus proche de {sigma:.0f})"
    else:
        bruitee = bruit_poivre_sel(img, densite / 100)
        cle = "sp"
        note_reglage = "filtres réglés sur du bruit poivre et sel"

    resultats = []
    for nom, f in construire_filtres(REGLAGES[cle]).items():
        t0 = time.perf_counter()
        sortie = f(bruitee)
        ms = (time.perf_counter() - t0) * 1000
        resultats.append((nom, sortie, psnr(img, sortie), ssim(img, sortie), ms))
    meilleur = max(resultats, key=lambda r: r[2])

    t0 = time.perf_counter()
    sortie_res = restaurer(MODELE, bruitee)
    ms_res = (time.perf_counter() - t0) * 1000
    p_res, s_res = psnr(img, sortie_res), ssim(img, sortie_res)

    tableau = [["Image bruitée", round(psnr(img, bruitee), 2), round(ssim(img, bruitee), 3), "-"]]
    for nom, _, p, s, ms in resultats:
        tableau.append([nom, round(p, 2), round(s, 3), round(ms, 1)])
    tableau.append(["Réseau (AE + sauts, résiduel)", round(p_res, 2), round(s_res, 3), round(ms_res, 1)])

    texte = (f"**Meilleure méthode classique : {meilleur[0]}** ({meilleur[2]:.2f} dB) — {note_reglage}.\n\n"
             f"**Réseau : {p_res:.2f} dB**, soit {p_res - meilleur[2]:+.2f} dB par rapport à elle.")
    if p_res < meilleur[2]:
        texte += "\n\nDans ce cas, le filtre classique fait mieux que le réseau."
    if type_bruit == "Gaussien" and not (8 <= sigma <= 55):
        texte += ("\n\n⚠️ σ est en dehors de la plage vue à l'entraînement (10 à 50) : "
                  "le réseau peut être peu fiable.")
    if type_bruit != "Gaussien":
        texte += ("\n\n⚠️ Le réseau n'a été entraîné que sur du bruit gaussien : "
                  "sur du poivre et sel, le filtre médian est en général meilleur.")

    return img, bruitee, meilleur[1], sortie_res, texte, tableau


with gr.Blocks(title="Débruitage d'images") as demo:
    gr.Markdown("# Débruitage d'images : filtres classiques et autoencodeur convolutionnel\n"
                "Charge une image : elle est convertie en niveaux de gris (512 pixels maximum), "
                "bruitée, puis restaurée par quatre filtres et par le réseau.")
    with gr.Row():
        entree = gr.Image(label="Image à traiter", type="numpy")
        with gr.Column():
            type_bruit = gr.Radio(["Gaussien", "Poivre et sel"], value="Gaussien", label="Type de bruit")
            sigma = gr.Slider(5, 80, value=25, step=1, label="Niveau σ (bruit gaussien, pixels de 0 à 255)")
            densite = gr.Slider(1, 30, value=10, step=1, label="Densité en % (poivre et sel)")
            bouton = gr.Button("Débruiter", variant="primary")
    with gr.Row():
        sortie_orig = gr.Image(label="Originale (gris)")
        sortie_bruit = gr.Image(label="Bruitée")
        sortie_cl = gr.Image(label="Meilleure méthode classique")
        sortie_res = gr.Image(label="Réseau")
    texte_res = gr.Markdown()
    tableau_res = gr.Dataframe(headers=["Méthode", "PSNR (dB)", "SSIM", "Temps (ms)"], interactive=False)
    EXEMPLES = RACINE / "app" / "exemples"
    gr.Examples(
        examples=[
            [str(EXEMPLES / "camera.png"), "Gaussien", 25, 10],
            [str(EXEMPLES / "coffee.png"), "Gaussien", 25, 10],
            [str(EXEMPLES / "chelsea.png"), "Gaussien", 25, 10],
            [str(EXEMPLES / "astronaut.png"), "Gaussien", 75, 10],
            [str(EXEMPLES / "camera.png"), "Poivre et sel", 25, 10],
        ],
        inputs=[entree, type_bruit, sigma, densite],
        outputs=[sortie_orig, sortie_bruit, sortie_cl, sortie_res, texte_res, tableau_res],
        fn=traiter, run_on_click=True, cache_examples=False,
        label="Exemples (un clic lance le traitement)",
    )
    bouton.click(traiter, [entree, type_bruit, sigma, densite],
                 [sortie_orig, sortie_bruit, sortie_cl, sortie_res, texte_res, tableau_res])

if __name__ == "__main__":
    demo.launch()