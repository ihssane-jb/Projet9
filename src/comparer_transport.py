"""Compare l'ancien et le nouveau detecteur Bus/Metro/Tram sur les lots de test et sur les bus d'une autre source."""
import json
from collections import Counter
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]


def classe_principale(m, im):
    b = m.predict(im, conf=.25, imgsz=320, device="cpu", verbose=False)[0].boxes
    return m.names[int(b.cls[int(b.conf.argmax())])] if len(b) else "rien"


if __name__ == "__main__":
    from ultralytics import YOLO
    coco = YOLO(str(ROOT / "models/yolov8n.pt"))
    sortie = {}
    for lot in ("val", "test"):
        arrets = [cv2.imread(str(p)) for p in sorted((ROOT / f"data/stop/{lot}/images").glob("*.jpg"))]
        arrets = [i for i in arrets if not len(coco.predict(i, conf=.2, classes=[5, 6], imgsz=640, device="cpu", verbose=False)[0].boxes)]
        bus = [cv2.imread(str(p)) for p in sorted((ROOT / f"data/route/{lot}/images").glob("*.jpg"))]
        for nom, fichier in (("transport_v1", "transport_v1"), ("transport_v2", "transport")):
            m = YOLO(str(ROOT / f"models/{fichier}.pt"))
            r = m.val(data=str(ROOT / "data/transport/data.yaml"), split=lot, imgsz=320, batch=8, device="cpu", workers=0, verbose=False, plots=False,
                      project="/tmp/val", name=nom + lot, exist_ok=True)
            c = Counter(classe_principale(m, i) for i in bus)
            f = sum(classe_principale(m, i) != "rien" for i in arrets)
            sortie[f"{nom} {lot}"] = dict(precision=float(r.box.mp), rappel=float(r.box.mr), map50=float(r.box.map50), map50_95=float(r.box.map),
                                          ap50={m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap50)},
                                          ap50_95={m.names[i]: float(v) for i, v in zip(r.box.ap_class_index, r.box.ap)},
                                          bus_autre_source=dict(c), vehicules_sur_arrets=[f, len(arrets)])
            print(f"{nom} {lot:4s} | mAP50 {r.box.map50:.1%} mAP50-95 {r.box.map:.1%} P {r.box.mp:.1%} R {r.box.mr:.1%} | AP50",
                  {m.names[i]: round(float(v), 3) for i, v in zip(r.box.ap_class_index, r.box.ap50)}, "| bus autre source", dict(c), f"| faux vehicules {f}/{len(arrets)}")
    (ROOT / "results/comparaison_transport.json").write_text(json.dumps(sortie, indent=1), encoding="utf-8")
