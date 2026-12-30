"""Figures du rapport et de la presentation, calculees a partir des resultats et des modeles livres."""
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from src.panneau_classique import charger, etapes, iou
from src.pipeline import Pipeline
from src.vision import preprocess

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "results/figures"
BLEU, GRIS, ROUGE = "#1f5f8b", "#b9c0c7", "#c0492f"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})


def rvb(i):
    return cv2.cvtColor(i, cv2.COLOR_BGR2RGB)


def sauver(nom):
    plt.savefig(DEST / nom, dpi=130, bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    DEST.mkdir(parents=True, exist_ok=True)
    # 1. Traitements classiques sur une photo de bus
    im = cv2.imread(str(ROOT / "examples/route_readable.jpg"))
    p = preprocess(im)
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.1), layout="constrained")
    for a, (t, i) in zip(axes, (("Image", rvb(im)), ("Bilatéral", p["denoise"]), ("CLAHE", p["contrast"]), ("Otsu", p["binary"]), ("Canny", p["edges"]))):
        a.imshow(i, cmap="gray")
        a.set_title(t)
        a.axis("off")
    axes[5].fill_between(range(256), p["histogram"], color=BLEU)
    axes[5].set(title="Histogramme", xlabel="Niveau de gris", yticks=[])
    sauver("traitements.png")

    # 2. Panneau : methode classique contre YOLO
    from ultralytics import YOLO
    yolo = YOLO(str(ROOT / "models/route.pt"))
    reglage = json.loads((ROOT / "results/panneau_classique.json").read_text())["reglage"]
    test = charger("test")
    reussis = [t for t in test if (b := etapes(t[1], *reglage)[2]) and max(iou(b[0], v) for v in t[2]) >= .5]
    rates = [t for t in test if not any(t is r for r in reussis)]
    choix = [reussis[1], reussis[-1], rates[1], rates[-1]]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), layout="constrained")
    for a, (_, i, v) in zip(axes, choix):
        i = i.copy()
        e = max(2, i.shape[0] // 200)
        b = yolo.predict(i, conf=.25, imgsz=320, device="cpu", verbose=False)[0].boxes.xyxy.tolist()
        c = etapes(i, *reglage)[2][:1]
        for boites, coul in ((b, (60, 200, 60)), (c, (40, 60, 235))):
            for q in boites:
                cv2.rectangle(i, (int(q[0]), int(q[1])), (int(q[2]), int(q[3])), coul, e)
        H, L = i.shape[:2]
        x, y = (v[0][0] + v[0][2]) / 2, (v[0][1] + v[0][3]) / 2
        r = 0.27 * L
        a.imshow(rvb(i[int(max(0, y - r * .6)):int(min(H, y + r * .8)), int(max(0, x - r)):int(min(L, x + 1.6 * r))]))
        a.axis("off")
    axes[0].set_title("Classique : réussi")
    axes[1].set_title("Classique : réussi")
    axes[2].set_title("Classique : échec")
    axes[3].set_title("Classique : échec")
    sauver("panneau.png")

    # 3. Ablation OCR
    A = json.loads((ROOT / "results/ablation_ocr.json").read_text(encoding="utf-8"))
    noms = {"CLAHE + x2": "CLAHE + x2", "Hauteur 96 px + Otsu + marge": "Otsu", "Bilateral + CLAHE + x2 (premiere version)": "Bilatéral + CLAHE + x2 (1re version)",
            "Niveaux de gris seuls": "Niveaux de gris seuls", "Gris x2": "Gris x2", "Hauteur 96 px + Otsu + fermeture + marge": "Otsu + fermeture",
            "Bilateral + x2": "Bilatéral + x2 (retenu)", "Hauteur 96 px + flou gaussien + marge": "Flou gaussien", "Hauteur 96 px + flou + CLAHE + marge": "Flou + CLAHE"}
    fig, a = plt.subplots(figsize=(9, 4.2), layout="constrained")
    for y, (k, n) in enumerate(noms.items()):
        d = A[k + " | libre"]["dev"]
        a.barh(y, d["exact"], color=BLEU if "retenu" in n else GRIS)
        a.barh(y, d["faux"], left=d["exact"], color=ROUGE)
        a.text(d["exact"] - .6, y, d["exact"], ha="right", va="center", color="white" if "retenu" in n else "black")
        a.text(d["exact"] + d["faux"] + .4, y, f"{d['faux']} faux", va="center", color=ROUGE)
    a.set(yticks=range(len(noms)), yticklabels=noms.values(), xlabel="Panneaux lisibles (sur 52)", xlim=(0, 56))
    sauver("ablation_ocr.png")

    # 4. Detecteur d'arrets avant et apres
    v1, v2 = YOLO(str(ROOT / "models/stop_v1.pt")), YOLO(str(ROOT / "models/stop.pt"))
    photos = [ROOT / "examples/route_readable.jpg", sorted((ROOT / "data/route/test/images").glob("00148*.jpg"))[0], ROOT / "examples/stop.jpg"]
    fig, axes = plt.subplots(1, 6, figsize=(15, 3), layout="constrained")
    for j, ph in enumerate(photos):
        for k, m in enumerate((v1, v2)):
            i = cv2.resize(cv2.imread(str(ph)), (480, 480))
            b = m.predict(cv2.imread(str(ph)), conf=.25, imgsz=320, device="cpu", verbose=False)[0]
            H, L = b.orig_shape
            for x, s in zip(b.boxes.xyxy.tolist(), b.boxes.conf.tolist()):
                q = [int(x[0] * 480 / L), int(x[1] * 480 / H), int(x[2] * 480 / L), int(x[3] * 480 / H)]
                cv2.rectangle(i, (max(4, q[0]), max(4, q[1])), (min(475, q[2]), min(475, q[3])), (30, 60, 230) if j < 2 else (60, 190, 60), 7)
            a = axes[2 * j + k]
            a.imshow(rvb(i))
            n = len(b.boxes)
            a.set_title(("Avant : " if k == 0 else "Après : ") + (f"arrêt ({max(b.boxes.conf.tolist()):.2f})".replace(".", ",") if n else "aucun arrêt"), fontsize=11)
            a.axis("off")
    sauver("arrets.png")

    # 5. Classe donnee aux 66 photos de bus d'une autre source
    T = json.loads((ROOT / "results/comparaison_transport.json").read_text())
    fig, a = plt.subplots(figsize=(9, 2.3), layout="constrained")
    for y, (k, n) in enumerate((("transport_v2 test", "Version finale"), ("transport_v1 test", "Première version"))):
        x = 0
        for c, coul in (("Bus", BLEU), ("Metro", ROUGE), ("Tram", "#d99a3d"), ("rien", GRIS)):
            v = T[k]["bus_autre_source"].get(c, 0)
            a.barh(y, v, left=x, color=coul, label={"Metro": "Métro (faux)", "Tram": "Tram (faux)", "rien": "Rien détecté"}.get(c, c) if y == 1 else None)
            if v:
                a.text(x + v / 2, y, v, ha="center", va="center", color="black" if c == "rien" else "white")
            x += v
    a.set(yticks=[0, 1], yticklabels=["Version finale", "Première version"], xlabel="Photos de bus (66)", xlim=(0, 66))
    a.legend(ncols=4, loc="lower center", bbox_to_anchor=(0.45, 1), frameon=False)
    sauver("classe_bus.png")

    # 6. Schema de la chaine
    fig, a = plt.subplots(figsize=(13, 4), layout="constrained")
    a.set(xlim=(0, 13), ylim=(0, 4))
    a.axis("off")

    def bloc(x, y, l, texte, coul="white", tc="black"):
        a.add_patch(plt.Rectangle((x, y), l, .8, facecolor=coul, edgecolor=BLEU, lw=1.4))
        a.text(x + l / 2, y + .4, texte, ha="center", va="center", color=tc, fontsize=11)

    def fleche(x1, y1, x2, y2):
        a.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", color="#444", lw=1.3))

    bloc(.1, 1.6, 1.6, "Photo\nJPG ou PNG")
    for y, t in ((3.0, "YOLO véhicules"), (1.6, "YOLO panneau de ligne"), (.2, "YOLO arrêts")):
        bloc(2.7, y, 2.6, t, BLEU, "white")
        fleche(1.7, 2.0, 2.7, y + .4)
    bloc(6.2, 1.6, 2.4, "Recadrage\nbilatéral, x2")
    bloc(9.4, 1.6, 1.5, "OCR", BLEU, "white")
    bloc(11.5, 1.6, 1.4, "Résultat\nJSON")
    bloc(6.2, 3.0, 2.4, "Bus, métro, tram")
    fleche(5.3, 3.4, 6.2, 3.4)
    fleche(5.3, 2.0, 6.2, 2.0)
    fleche(8.6, 2.0, 9.4, 2.0)
    fleche(10.9, 2.0, 11.5, 2.0)
    a.plot([8.6, 12.2], [3.4, 3.4], color="#444", lw=1.3)
    fleche(12.2, 3.4, 12.2, 2.4)
    a.plot([5.3, 7.4], [.6, .6], color="#444", lw=1.3)
    fleche(7.4, .6, 7.4, 1.6)
    sauver("schema.png")

    # 7. Exemples de sortie complete
    pipe = Pipeline()
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.1), layout="constrained")
    for a, n in zip(axes, ("route_readable", "transport", "stop", "route")):
        r, vis = pipe.predict(cv2.imread(str(ROOT / f"examples/{n}.jpg")))
        vis = cv2.imread(str(ROOT / f"examples/{n}.jpg"))
        e = max(3, vis.shape[0] // 150)
        titres = []
        for d in r["detections"]:
            x = list(map(int, d["box"]))
            cv2.rectangle(vis, (max(e, x[0]), max(e, x[1])), (min(vis.shape[1] - e, x[2]), min(vis.shape[0] - e, x[3])), {"transport": (60, 200, 60), "route": (0, 170, 255), "stop": (230, 150, 30)}[d["task"]], e)
            nom = {"LED-Panel": "ligne " + (d["route_candidates"] or ["non lue"])[0], "bus-stop": "arrêt"}.get(d["label"], d["label"])
            titres.append(f"{nom} {d['confidence']:.2f}".replace(".", ","))
        a.imshow(rvb(vis))
        a.set_title("\n".join(titres[:2]), fontsize=11)
        a.axis("off")
    sauver("exemples.png")
