# Ce qui a changé entre la première version et la version finale

| Changement | Raison | Preuve |
|---|---|---|
| CLAHE retiré avant l'OCR | Il faisait passer de 37 à 19 numéros lus sur 52 | `results/ablation_ocr.txt` |
| Détecteur de véhicules réentraîné avec 62 bus et 76 arrêts sans véhicule | Il appelait « Métro » 24 bus sur 66 | `results/comparaison_transport.json` |
| Détecteur d'arrêts réentraîné avec 126 véhicules sans arrêt | Il voyait un arrêt sur 55 véhicules sur 87 | `results/comparaison_arrets.txt` |
| Méthode classique ajoutée pour le panneau | Comparer les techniques du cours à YOLO | `results/panneau_classique.txt` |

Les boîtes des 62 bus ajoutés viennent du YOLOv8n d'origine (classe bus), contrôlées à l'œil. Les lots de test n'ont pas servi à l'entraînement.
