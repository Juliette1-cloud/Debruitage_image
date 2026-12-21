# Débruitage d'images par autoencodeur convolutionnel

Projet de Vision par Ordinateur (Junia). Comparaison de quatre filtres classiques
(gaussien, médian, bilatéral, non-local means) et d'autoencodeurs convolutionnels
sur du bruit gaussien et poivre et sel. Jeu de données : BSD500, patches 64×64 en niveaux de gris.

## Résultat principal (test, 2000 patches, PSNR en dB)

| Méthode | σ = 10 | σ = 25 | σ = 50 |
|---|---|---|---|
| Meilleur filtre classique | 32,31 | 27,22 | 24,16 |
| AE + connexions de saut, résiduel (modèle final) | 33,78 | 29,34 | 26,16 |

Limite principale : le modèle final est peu robuste hors de sa plage d'entraînement
(σ = 75, poivre et sel), où un filtre classique fait mieux. Détails dans le rapport.

## Installation

```
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## Démonstration (fonctionne sans réentraînement)

```
python app/app.py
```

Ouvrir l'adresse affichée (http://127.0.0.1:7860). Charger une image (ou cliquer sur un exemple),
choisir le type et le niveau de bruit, puis cliquer sur « Débruiter ».

## Données

1. Télécharger BSDS500 (miroir GitHub BIDS/BSDS500, « Download ZIP") et le décompresser dans `data/`.
2. Exécuter les cellules de préparation de `debruitage.ipynb` : elles créent `data/patches.npz`
   (patches train / val / test) et `outputs/metrics/decoupage.csv` (images de chaque ensemble).

## Entraînement (GPU recommandé)

Notebook d'entraînement exécuté sur Google Colab (GPU T4, environ 5 minutes par modèle) :
`notebooks/entrainement_colab.ipynb`. Paramètres : `configs/default.yaml` (documentation,
non lu par le code). Les poids sont enregistrés dans `outputs/checkpoints/`.
Seul le modèle final (`aeskip_residuel.pt`, 1,87 Mo) est versionné dans le dépôt.

## Évaluation

Cellules d'évaluation de `debruitage.ipynb` (processeur, environ 11 minutes) :
réglage des filtres sur la validation, puis évaluation unique sur le test.
Résultats : `outputs/metrics/resultats_test.csv`. Figures : `outputs/figures/`.

## Organisation

- `src/` : `models.py` (réseaux), `classical_baseline.py` (filtres), `utils.py` (bruit, métriques)
- `app/` : démo Gradio et images d'exemple
- `outputs/` : métriques, figures, checkpoint final
- `report/` : rapport technique

## Reproductibilité

Graines fixées (entraînement : 0 ; bruit de test : 2000 + σ). Découpage sauvegardé dans `decoupage.csv`.
Versions des bibliothèques dans `requirements.txt`.

## Limites

Un seul entraînement par modèle, un seul tirage de bruit, patches 64×64, test sur 2000 patches
(10 par image). Les écarts inférieurs à 0,3 dB ne sont pas concluants.