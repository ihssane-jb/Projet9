"""Reentraine le detecteur d'arrets avec des images negatives (vehicules sans arret annote).

Le premier modele (5 epoques, uniquement des photos d'arrets) signalait un arret sur la plupart des bus.
Les negatifs viennent des lots train et validation des deux autres jeux ; aucun test n'est utilise ici.
"""
import json
import shutil
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/stop_v2"


def preparer():
    if DEST.exists():
        shutil.rmtree(DEST)
    for lot in ("train", "val"):
        (DEST / lot / "images").mkdir(parents=True)
        (DEST / lot / "labels").mkdir(parents=True)
        for p in sorted((ROOT / f"data/stop/{lot}/images").glob("*.jpg")):
            shutil.copy2(p, DEST / lot / "images" / p.name)
            shutil.copy2(ROOT / f"data/stop/{lot}/labels/{p.stem}.txt", DEST / lot / "labels" / f"{p.stem}.txt")
        for jeu in ("route", "transport"):
            vus = set()
            for r in json.loads((ROOT / f"data/{jeu}/manifest.json").read_text()):
                if r["split"] != lot or r["group"] in vus:
                    continue
                vus.add(r["group"])
                p = ROOT / f"data/{jeu}" / r["image"].replace("\\", "/")
                shutil.copy2(p, DEST / lot / "images" / f"neg_{jeu}_{p.name}")
                (DEST / lot / "labels" / f"neg_{jeu}_{p.stem}.txt").write_text("")
        print(lot, len(list((DEST / lot / "images").glob("*"))), "images dont", len(list((DEST / lot / "images").glob("neg_*"))), "negatives")
    (DEST / "data.yaml").write_text(yaml.safe_dump(dict(path=str(DEST), train="train/images", val="val/images", nc=1, names=["bus-stop"])))


if __name__ == "__main__":
    import torch
    from ultralytics import YOLO
    preparer()
    torch.set_num_threads(4)
    debut = time.perf_counter()
    m = YOLO(str(ROOT / "models/yolov8n.pt"))
    m.train(data=str(DEST / "data.yaml"), epochs=15, imgsz=320, batch=8, device="cpu", workers=0, seed=42, deterministic=True,
            project=str(ROOT / "results/training"), name="stop_v2", exist_ok=True, pretrained=True, plots=True, cache=False, amp=False,
            degrees=3, translate=.05, scale=.2, fliplr=0, flipud=0, mosaic=0, close_mosaic=0)
    shutil.copy2(m.trainer.best, ROOT / "models/stop.pt")
    print(f"duree {time.perf_counter() - debut:.0f} s")
