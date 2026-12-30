"""Compare l'ancien et le nouveau detecteur d'arrets. Le seuil est choisi sur validation, la mesure faite sur test."""
import json
from pathlib import Path

import cv2

from src.fausses_alertes import verite
from src.panneau_classique import iou

ROOT = Path(__file__).resolve().parents[1]
SEUILS = [s / 100 for s in range(10, 91, 5)]


def scores(modele, lot):
    """Score du meilleur arret bien place (photos d'arrets) et meilleur score sur les vehicules (fausse alerte)."""
    vrais, faux = [], []
    for jeu in ("stop", "route", "transport"):
        for p in sorted((ROOT / f"data/{jeu}/{lot}/images").glob("*.jpg")):
            im = cv2.imread(str(p))
            b = modele.predict(im, conf=.05, imgsz=320, device="cpu", verbose=False)[0].boxes
            if jeu == "stop":
                v = verite(p, im.shape)
                vrais += [max([float(s) for x, s in zip(b.xyxy, b.conf) if iou(x.tolist(), t) >= .5], default=0) for t in v]
            else:
                faux.append(max(b.conf.tolist(), default=0))
    return vrais, faux


if __name__ == "__main__":
    from ultralytics import YOLO
    sortie = {}
    for nom, fichier in (("stop_v1", "stop_v1"), ("stop_v2", "stop")):
        m = YOLO(str(ROOT / f"models/{fichier}.pt"))
        (vv, vf), (tv, tf) = scores(m, "val"), scores(m, "test")
        part = lambda x, s: sum(a >= s for a in x) / len(x)
        seuil = max(SEUILS, key=lambda s: part(vv, s) - part(vf, s))
        sortie[nom] = dict(seuil=seuil)
        for s in sorted({.25, seuil}):
            print(f"{nom} seuil {s:.2f} | val : arrets {sum(a >= s for a in vv)}/{len(vv)}, fausses alertes {sum(a >= s for a in vf)}/{len(vf)}"
                  f" | test : arrets {sum(a >= s for a in tv)}/{len(tv)}, fausses alertes {sum(a >= s for a in tf)}/{len(tf)}")
            sortie[nom][str(s)] = dict(arrets=[sum(a >= s for a in tv), len(tv)], fausses=[sum(a >= s for a in tf), len(tf)])
        r = m.val(data=str(ROOT / "data/stop/data.yaml"), split="test", imgsz=320, batch=8, device="cpu", workers=0, verbose=False, plots=False, project="/tmp/val", name=nom, exist_ok=True)
        sortie[nom]["map50"], sortie[nom]["map50_95"] = float(r.box.map50), float(r.box.map)
        print(f"{nom} mAP50 {r.box.map50:.1%}  mAP50-95 {r.box.map:.1%}")
    (ROOT / "results/comparaison_arrets.json").write_text(json.dumps(sortie, indent=1), encoding="utf-8")
