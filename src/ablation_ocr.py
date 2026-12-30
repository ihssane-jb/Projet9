"""Effet de chaque traitement classique sur la lecture des numeros de ligne.

Choix du reglage sur les panneaux train et validation (jamais vus par l'OCR, qui est preentraine),
puis une seule mesure sur les 8 panneaux de test deja utilises par ocr_benchmark.py.
"""
import json
from pathlib import Path

import cv2
import numpy as np

from src.vision import edit_distance, route_candidates

ROOT = Path(__file__).resolve().parents[1]


def gris(i):
    return cv2.cvtColor(i, cv2.COLOR_BGR2GRAY)


def bilateral(g):
    return cv2.bilateralFilter(g, 7, 50, 50)


def clahe(g):
    return cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8)).apply(g)


def x2(g):
    return cv2.resize(g, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


def hauteur(g, h=96):
    e = h / g.shape[0]
    return cv2.resize(g, None, fx=e, fy=e, interpolation=cv2.INTER_CUBIC if e > 1 else cv2.INTER_AREA)


def lisser(g, k=0.03):
    """Flou gaussien proportionnel a la hauteur : relie les points des afficheurs a LED."""
    return cv2.GaussianBlur(g, (0, 0), max(0.5, k * g.shape[0]))


def marge(g, part=0.35):
    m = int(part * g.shape[0])
    return cv2.copyMakeBorder(g, m, m, m, m, cv2.BORDER_CONSTANT, value=int(np.median(np.r_[g[0], g[-1], g[:, 0], g[:, -1]])))


def otsu(g):
    return cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def fermeture(b):
    n = max(3, int(0.06 * b.shape[0]) | 1)
    return cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))


VARIANTES = {
    "Niveaux de gris seuls": lambda i: gris(i),
    "Gris x2": lambda i: x2(gris(i)),
    "Bilateral + x2": lambda i: x2(bilateral(gris(i))),
    "CLAHE + x2": lambda i: x2(clahe(gris(i))),
    "Bilateral + CLAHE + x2 (premiere version)": lambda i: x2(clahe(bilateral(gris(i)))),
    "Hauteur 96 px": lambda i: hauteur(gris(i)),
    "Hauteur 96 px + marge": lambda i: marge(hauteur(gris(i))),
    "Hauteur 96 px + flou gaussien + marge": lambda i: marge(lisser(hauteur(gris(i)))),
    "Hauteur 96 px + flou + CLAHE + marge": lambda i: marge(clahe(lisser(hauteur(gris(i))))),
    "Hauteur 96 px + Otsu + marge": lambda i: marge(otsu(hauteur(gris(i)))),
    "Hauteur 96 px + flou + Otsu + marge": lambda i: marge(otsu(lisser(hauteur(gris(i))))),
    "Hauteur 96 px + Otsu + fermeture + marge": lambda i: marge(fermeture(otsu(hauteur(gris(i))))),
}


def lire(lecteur, image, chiffres):
    options = dict(allowlist="0123456789") if chiffres else {}
    textes = lecteur.readtext(image, detail=1, paragraph=False, **options)
    c = route_candidates(" ".join(s for _, s, p in textes if p >= .3))
    return c[0] if c else ""


def mesurer(lecteur, lignes, dossier, traitement, chiffres):
    exact = erreurs = caracteres = fausses = lisibles = 0
    detail = []
    for r in lignes:
        lu = lire(lecteur, traitement(cv2.imread(str(dossier / r["roi"]))), chiffres)
        detail.append((r["roi"], r["numero"], lu))
        if r["numero"]:
            lisibles += 1
            exact += lu == r["numero"]
            erreurs += edit_distance(r["numero"], lu)
            caracteres += len(r["numero"])
        else:
            fausses += bool(lu)
    return dict(exact=exact, lisibles=lisibles, cer=erreurs / caracteres, faux=sum(bool(l) and l != v for _, v, l in detail if v),
                fausses_lectures=fausses, illisibles=len(lignes) - lisibles, detail=detail)


if __name__ == "__main__":
    import easyocr
    lecteur = easyocr.Reader(["en", "fr"], gpu=False, model_storage_directory=str(ROOT / "models/ocr"), download_enabled=False, verbose=False)
    d_dev, d_test = ROOT / "examples/ocr_dev", ROOT / "examples/ocr_rois"
    dev = json.loads((d_dev / "annotations.json").read_text())
    test = [dict(roi=r["roi"], numero=r["route_truth"]) for r in json.loads((d_test / "annotations.json").read_text(encoding="utf-8"))]
    sortie = {}
    print(f"{'Traitement':48s} chiffres |  exact dev   CER   lu faux | lecture sur illisible | exact test  CER  illisible")
    for nom, f in VARIANTES.items():
        for chiffres in (False, True):
            a, b = mesurer(lecteur, dev, d_dev, f, chiffres), mesurer(lecteur, test, d_test, f, chiffres)
            sortie[f"{nom} | {'chiffres' if chiffres else 'libre'}"] = dict(dev=a, test=b)
            print(f"{nom:48s} {'oui' if chiffres else 'non':8s} | {a['exact']:3d}/{a['lisibles']}  {a['cer']:6.1%}  {a['faux']:3d}     |"
                  f"   {a['fausses_lectures']:2d}/{a['illisibles']}               | {b['exact']}/{b['lisibles']}  {b['cer']:6.1%}  {b['fausses_lectures']}/{b['illisibles']}")
    (ROOT / "results/ablation_ocr.json").write_text(json.dumps(sortie, indent=1, ensure_ascii=False), encoding="utf-8")
