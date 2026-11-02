# Écarts au plan et critères mal posés

- Partie A : `src/hids/pipeline.py` et `src/hids/representation_cv.py` sont ajoutés hors de l'architecture du plan. L'IM est calculée par `discrete_mutual_information`, vectorisée et testée égale à `mutual_info_classif` à 1e-10, pour rendre la sélection par pli réalisable. L'ancienne sortie à seuil global est gardée dans `outputs/representation/summary_seuil_global.csv`.
- Partie B : 59 appels au lieu de 60 (29 rares), car seuls 29 appels non fréquents atteignent 200 occurrences au train. Le seuil n'est pas abaissé. ZINB ajusté sur toutes les traces, sans sous-échantillon.
