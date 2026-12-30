"""Reentraine le detecteur Bus/Metro/Tram avec des bus d'une autre source et des photos d'arrets vides.

Le premier modele, appris sur 93 images, appelait souvent "Metro" les bus du jeu Bus Route Number.
Ce jeu n'annote pas les vehicules : les boites de bus viennent du YOLOv8n d'origine (classe bus de COCO).
Aucun lot de test n'est utilise ici.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/transport_v2"


def une_par_scene(jeu, lot):
    vus = set()
    for r in json.loads((ROOT / f"data/{jeu}/manifest.json").read_text()):
        if r["split"] == lot and r["group"] not in vus:
            vus.add(r["group"])
            yield ROOT / f"data/{jeu}" / r["image"].replace("\\", "/")


def preparer(coco):
    if DEST.exists():
        shutil.rmtree(DEST)
    for lot in ("train", "val"):
        (DEST / lot / "images").mkdir(parents=True)
        (DEST / lot / "labels").mkdir(parents=True)
        for p in sorted((ROOT / f"data/transport/{lot}/images").glob("*.jpg")):
            shutil.copy2(p, DEST / lot / "images" / p.name)
            shutil.copy2(ROOT / f"data/transport/{lot}/labels/{p.stem}.txt", DEST / lot / "labels" / f"{p.stem}.txt")
        bus = ecartees = 0
        for p in une_par_scene("route", lot):
            b = coco.predict(cv2.imread(str(p)), conf=.5, classes=[5], imgsz=640, device="cpu", verbose=False)[0].boxes
            if not len(b):
                ecartees += 1
                continue
            bus += 1
            shutil.copy2(p, DEST / lot / "images" / f"bus_{p.name}")
            (DEST / lot / "labels" / f"bus_{p.stem}.txt").write_text("\n".join("0 " + " ".join(f"{v:.6f}" for v in x) for x in b.xywhn.tolist()))
        arrets = 0
        for p in une_par_scene("stop", lot):                # arrets sans vehicule visible
            if len(coco.predict(cv2.imread(str(p)), conf=.2, classes=[5, 6], imgsz=640, device="cpu", verbose=False)[0].boxes):
                continue
            arrets += 1
            shutil.copy2(p, DEST / lot / "images" / f"neg_{p.name}")
            (DEST / lot / "labels" / f"neg_{p.stem}.txt").write_text("")
        print(lot, "bus ajoutes", bus, "| ecartes", ecartees, "| arrets sans vehicule", arrets, flush=True)
    noms = yaml.safe_load((ROOT / "data/transport/data.yaml").read_text())["names"]
    (DEST / "data.yaml").write_text(yaml.safe_dump(dict(path=str(DEST), train="train/images", val="val/images", nc=3, names=noms)))


if __name__ == "__main__":
    import torch
    from ultralytics import YOLO
    preparer(YOLO(str(ROOT / "models/yolov8n.pt")))
    if "--preparer" in sys.argv:
        raise SystemExit
    torch.set_num_threads(4)
    debut = time.perf_counter()
    m = YOLO(str(ROOT / "models/yolov8n.pt"))
    m.train(data=str(DEST / "data.yaml"), epochs=25, imgsz=320, batch=8, device="cpu", workers=0, seed=42, deterministic=True,
            project=str(ROOT / "results/training"), name="transport_v2", exist_ok=True, pretrained=True, plots=True, cache=False, amp=False,
            degrees=3, translate=.05, scale=.2, fliplr=0, flipud=0, mosaic=0, close_mosaic=0)
    shutil.copy2(m.trainer.best, ROOT / "models/transport.pt")
    print(f"duree {time.perf_counter() - debut:.0f} s")
