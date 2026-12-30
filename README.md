# Projet 9 : reconnaissance des transports publics

L'application regarde une photo et indique le véhicule (bus, métro, tram), le numéro de ligne et la présence d'un arrêt. Elle fonctionne sur processeur, sans Internet une fois installée.

## Installer et lancer (Windows, Python 3.12)

Décompresser dans un chemin court, par exemple `C:\Projets\Projet9`, puis ouvrir PowerShell dans ce dossier :

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\Lancer_Application.cmd
```

Choisir « Exemple fourni », une image, puis « Analyser ». Une vidéo de secours est dans `demo_video/demonstration.mp4`.

## Contenu

| Dossier | Contenu |
|---|---|
| `app.py` | Interface Streamlit |
| `src/` | Préparation, entraînement, traitement d'image, OCR, évaluation |
| `data/` | 725 images annotées, lots train / val / test |
| `models/` | Trois détecteurs YOLOv8n, HOG + SVM, OCR. `stop_v1` et `transport_v1` : premières versions, pour comparer |
| `examples/` | Photos de démonstration et panneaux transcrits à la main |
| `results/` | Mesures, figures et journaux. `version_initiale/` : résultats de la première version |
| `tests/` | 10 tests automatiques |
| `docs/` | Sujet, architecture, sources, guide de démonstration |

## Refaire les mesures

Remplacer `python` par `.\.venv\Scripts\python.exe`.

| Commande | Mesure |
|---|---|
| `python -m unittest discover -s tests` | Les 10 tests |
| `python -m src.panneau_classique` | Panneau : techniques du cours contre YOLO |
| `python -m src.ablation_ocr` | Effet de chaque prétraitement sur la lecture |
| `python -m src.ocr_benchmark` puis `python -m src.evaluate_pipeline` | Lecture sur les 8 panneaux de test |
| `python -m src.baseline` | HOG + SVM |
| `python -m src.comparer_transport` | Détecteur de véhicules, avant et après |
| `python -m src.comparer_arrets` | Détecteur d'arrêts, avant et après |
| `python -m src.demo` puis `python -m src.figures` | Images de démonstration et figures |

Réentraîner (facultatif, remplace les modèles livrés) : `python -m src.train --task route`, `python -m src.train_transport_v2`, `python -m src.train_arrets_v2`.

## Résultats sur le test

| Tâche | Première version | Version finale |
|---|---|---|
| Véhicules, mAP50 | 62,9 % | 70,7 % |
| Bus du jeu Bus Route Number appelés « Bus » | 31 / 66 | 63 / 66 |
| Panneau de ligne, mAP50 | 98,5 % | 98,5 % (inchangé) |
| Arrêts trouvés, seuil 0,25 | 15 / 20 | 20 / 20 |
| Fausses alertes d'arrêt sur des véhicules | 55 / 87 | 1 / 87 |
| Numéros lus | 5 / 8 | 6 / 8 |

## Limites

Petits lots de test, aucune photo marocaine, pas de lecture de l'arabe, pas de nom d'arrêt, pas de réponse vocale. Une photo d'arrêt demande environ 10 secondes à cause de l'OCR. Ce prototype ne doit pas servir à guider une personne.

## Sources

Jeux Roboflow sous licence CC BY 4.0, détaillés dans `docs/SOURCES.md`. Ultralytics est sous licence AGPL-3.0, EasyOCR sous Apache-2.0. Les exports d'origine sont dans le dépôt : https://github.com/ayoubinto/Projet9-Reconnaissance-Transports
