# Écarts au plan et critères mal posés

- Partie A : `src/hids/pipeline.py` et `src/hids/representation_cv.py` sont ajoutés hors de l'architecture du plan. L'IM est calculée par `discrete_mutual_information`, vectorisée et testée égale à `mutual_info_classif` à 1e-10, pour rendre la sélection par pli réalisable. L'ancienne sortie à seuil global est gardée dans `outputs/representation/summary_seuil_global.csv`.
- Partie B : 59 appels au lieu de 60 (29 rares), car seuls 29 appels non fréquents atteignent 200 occurrences au train. Le seuil n'est pas abaissé. ZINB ajusté sur toutes les traces, sans sous-échantillon.
- Partie C : critère mal posé. La couverture de l'ellipse de rayon 1,2816 pour d = 2 vaut 0,5601, pas 0,5603 comme écrit dans la consigne (1 - exp(-1,2816²/2) = 0,56012). Le test vérifie 0,5601, calcul à la main écrit dans le test. Les deux autres valeurs (2,1460 et 4,4721) et Hoeffding sont conformes.
