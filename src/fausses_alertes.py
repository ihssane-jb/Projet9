"""Applique les trois premiers detecteurs a tous les lots et compte les fausses alertes croisees."""
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def verite(p, forme):
    h, l = forme[:2]
    sortie = []
    for ligne in (p.parent.parent / "labels" / f"{p.stem}.txt").read_text().splitlines():
        if ligne.strip():
            _, x, y, bl, bh = map(float, ligne.split())
            sortie.append([(x - bl / 2) * l, (y - bh / 2) * h, (x + bl / 2) * l, (y + bh / 2) * h])
    return sortie


if __name__ == "__main__":
    from ultralytics import YOLO
    modeles = {t: YOLO(str(ROOT / f"models/{f}.pt")) for t, f in (("transport", "transport_v1"), ("route", "route"), ("stop", "stop_v1"))}
    sortie = []
    for jeu in modeles:
        for lot in ("val", "test"):
            for p in sorted((ROOT / f"data/{jeu}/{lot}/images").glob("*.jpg")):
                im = cv2.imread(str(p))
                r = dict(jeu=jeu, lot=lot, image=p.name, forme=im.shape[:2], verite=verite(p, im.shape), detections={})
                for t, m in modeles.items():
                    b = m.predict(im, conf=.05, imgsz=320, device="cpu", verbose=False)[0].boxes
                    r["detections"][t] = [dict(classe=m.names[int(c)], score=float(s), boite=x.tolist()) for x, s, c in zip(b.xyxy, b.conf, b.cls)]
                sortie.append(r)
    (ROOT / "results/version_initiale/detections_croisees.json").write_text(json.dumps(sortie), encoding="utf-8")
    print(len(sortie), "images")
