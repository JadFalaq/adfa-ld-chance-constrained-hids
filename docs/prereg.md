# Pré-enregistrement de l'expérience décisive

> **PROPOSÉ, non validé par l'utilisateur.** Aucune valeur de ce brouillon n'engage tant que `docs/USER_APPROVAL.txt` n'existe pas et que `scripts/11_freeze.py` n'a pas été lancé.

## Définition de S(p) (D7 mise à jour)

Pour une classe y, S_y(p) est la fraction des traces de classe y telles que y(wᵀx + b) >= 1 (ξ = 0 pour class_cal), **conditionnelle à la non-abstention**, toujours rapportée avec le taux d'abstention. Unité indépendante : la trace pour Normal, le dossier d'attaque pour Attack (18 dossiers, bootstrap par grappes approximatif).

## Valeurs gelées

| Paramètre | Valeur |
| --- | --- |
| Représentation | unigramme (n sans objet) |
| K | sans objet, d = 150 appels moins le filtre de support |
| Transformation | log1p |
| Standardisation | non |
| Support minimal | 1 |
| Modèle principal | class_cal, ridge_c = 0.1, C = 1.0, fit_fraction = 0.5 (choisis par CV interne) |
| p | 0,80 ; 0,90 ; 0,95 |
| delta | 0,03 |
| Delta | 0,05 |
| FPR cible | 1 % |

Note : la short-list a retenu ridge_c = 0.01 et C = 100.0 pour comparer les représentations ; les modèles gelés portent la configuration choisie par CV interne à la partie E, écrite dans `outputs/models/MANIFEST.json`.

## Hypothèses confirmatoires

Test scellé : 3372 normales scellées et 241 attaques (dossiers 8 à 10).

| H | H0 | H1 | Variable | Effet minimal utile | Test | Abandon |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | S_Normal < p - delta | S_Normal >= p - delta | class_cal gaussian p = 0,90 | delta = 0,03 | Borne inférieure de Clopper-Pearson unilatérale | Abstention du modèle gelé |
| H2 | S_Normal < p - delta | S_Normal >= p - delta | class_cal Cantelli p = 0,90 | delta = 0,03 | Idem | Abstention du modèle gelé |
| H3 | S_Normal(scellé) >= S_Normal(hors échantillon train) - delta | S_Normal(scellé) < S_Normal(hors échantillon train) - delta | class_cal gaussian p = 0,90 | delta = 0,03 | Binomial exact unilatéral contre la valeur fixée | Abstention du modèle gelé |
| H4 | rappel(class_cal) - rappel(svc) <= -Delta | rappel(class_cal) - rappel(svc) > -Delta | Rappel à FPR 1 % | Delta = 0,05 | IC de la différence par bootstrap de dossiers ; « non concluant » admis | Abstention du modèle gelé |
| H5 | S_Normal < p - delta | S_Normal >= p - delta | Variante tampon p = 0,90 | delta = 0,03 | Idem H1 | Abstention du modèle gelé |

Correction de Holm sur H1 à H5. Critère d'abandon : abstention du modèle gelé, hypothèses alors « non évaluables », ce qui est un résultat.

Limite de H3 : la valeur de référence hors échantillon est traitée comme fixée, alors qu'elle est elle-même estimée.

## État connu avant le verrou

- class_cal Cantelli p = 0,90 : ABSTENTION. H2 sera donc « non évaluable ».
- Variante tampon : ABSTENTION. H5 sera donc « non évaluable ».
- La moitié d'exploration a donné S_Normal = 0,826 (descriptif, partie F). H3 et H1 ne sont donc pas formulées à l'aveugle vis-à-vis de ce résultat, même si les traces scellées n'ont jamais été lues.

## Baselines

svc, RandomForest (mêmes colonnes), STIDE (fenêtres de 6), class, hybrid, ls (définition provisoire D8). Résultats par modèle dans `docs/results_final.md`.

## Règles pour les résultats nuls

Toutes les lignes sont rapportées, favorables ou non. Un résultat nul ou une abstention ne change aucune valeur gelée. Toute modification passe par un `prereg_v2.md`, le verrou v1 restant valable.

## Puissance

Erreur-type de S pour 3372 normales à S = 0,90 : sqrt(0,9 × 0,1 / 3372) = 0,0052, soit une demi-largeur d'environ 0,0085 à 95 % unilatéral, petite devant delta = 0,03. Attack : 18 grappes, les IC restent larges et « non concluant » est une issue attendue de H4.

## Limites

Aucun identifiant de session ; des quasi-doublons peuvent exister entre les moitiés de D11 ; 18 grappes d'attaque ; la moitié d'exploration a informé la variante tampon.
