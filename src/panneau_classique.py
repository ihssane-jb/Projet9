"""Localise l'afficheur a LED sans apprentissage profond : couleur, morphologie, puis forme et position.

Les quatre reglages sont choisis sur les images train et validation, puis mesures une fois sur le test.
"""
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from src.fausses_alertes import verite

ROOT = Path(__file__).resolve().parents[1]


def etapes(im, sat, val, taille, marge):
    """Renvoie le masque ambre, le masque ferme et les boites candidates, de gauche a droite."""
    e = 640 / max(im.shape[:2])
    petite = cv2.resize(im, None, fx=e, fy=e, interpolation=cv2.INTER_AREA)
    h, s, v = cv2.split(cv2.cvtColor(cv2.GaussianBlur(petite, (3, 3), 0), cv2.COLOR_BGR2HSV))
    ambre = np.uint8((h >= 3) & (h <= 28) & (s >= sat) & (v >= val)) * 255
    ferme = cv2.morphologyEx(ambre, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (taille, taille)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(ferme)
    H, L = ferme.shape
    morceaux = []
    for x, y, l, ht, aire in stats[1:]:
        if ht >= 8 and l >= 4 and ht <= 0.2 * H and l <= 0.6 * L and y + ht / 2 <= 0.45 * H and ht <= 6 * l and aire >= 0.2 * l * ht:
            morceaux.append((x, y, l, ht, aire))          # ni trop petit, ni trop grand, ni trop bas, ni une barre
    if not morceaux:
        return ambre, ferme, []
    x0, y0, l0, h0, _ = max(morceaux, key=lambda m: m[4])  # le plus grand texte donne la ligne de l'afficheur
    ligne = [m for m in morceaux if abs(m[1] + m[3] / 2 - y0 - h0 / 2) < 0.7 * max(h0, m[3]) and m[3] >= 0.5 * h0]
    boites = []
    for x, y, l, ht, _ in sorted(ligne):                   # le numero est l'element le plus a gauche
        mx, my = marge * ht, marge * ht
        boites.append([(x - mx) / e, (y - my) / e, (x + l + mx) / e, (y + ht + my) / e])
    return ambre, ferme, boites


def iou(a, b):
    l, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    i = max(0, l) * max(0, h)
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def couvre(a, b):
    """Part de la boite vraie b contenue dans la boite predite a."""
    l, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(0, l) * max(0, h) / ((b[2] - b[0]) * (b[3] - b[1]))


def charger(lot):
    vus, sortie = set(), []
    for r in json.loads((ROOT / "data/route/manifest.json").read_text()):
        if r["split"] == lot and r["group"] not in vus:                       # une image par scene
            vus.add(r["group"])
            p = ROOT / "data/route" / r["image"].replace("\\", "/")
            im = cv2.imread(str(p))
            if verite(p, im.shape):
                sortie.append((p, im, verite(p, im.shape)))
    return sortie


def score(jeu, reglage):
    r = [(max(iou(b[0], t) for t in v), max(couvre(b[0], t) for t in v)) if (b := etapes(im, *reglage)[2]) else (0, 0) for _, im, v in jeu]
    return np.array(r)


if __name__ == "__main__":
    dev, test = charger("train") + charger("val"), charger("test")
    essais = {k: score(dev, k) for k in itertools.product((60, 90, 120, 150), (70, 100, 130, 160), (3, 5, 7, 9, 11), (0.05, 0.15, 0.25))}
    meilleur = max(essais, key=lambda k: ((essais[k][:, 0] >= .5).mean(), essais[k][:, 0].mean()))
    print("Reglage retenu (saturation, valeur, fermeture, marge) :", meilleur)
    sortie = dict(reglage=meilleur)
    for nom, jeu in (("train+val", dev), ("test", test)):
        s = score(jeu, meilleur)
        sortie[nom] = dict(images=len(jeu), iou50=float((s[:, 0] >= .5).mean()), couvert=float((s[:, 1] >= .8).mean()))
        print(f"{nom:10s} {len(jeu)} scenes : IoU >= 0,5 {np.sum(s[:, 0] >= .5)}, numero entierement couvert {np.sum(s[:, 1] >= .8)}")
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "models/route.pt"))
    ok = 0
    for _, im, v in test:
        b = m.predict(im, conf=.25, imgsz=320, device="cpu", verbose=False)[0].boxes
        ok += len(b) > 0 and max(iou(b.xyxy[int(b.conf.argmax())].tolist(), t) for t in v) >= .5
    sortie["yolo_test_iou50"] = ok / len(test)
    print(f"YOLO sur les memes {len(test)} scenes de test : IoU >= 0,5 {ok}")
    (ROOT / "results/panneau_classique.json").write_text(json.dumps(sortie, indent=1), encoding="utf-8")
