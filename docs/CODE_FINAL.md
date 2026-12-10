# Finalisation du code avant la présentation

Travail du 2026-12-03 au 2026-12-10. Tous les ajouts sont additifs. Le scellé, `docs/prereg.lock.json`, les modèles gelés, `run.py` et `PLAN_CODE.md` n'ont pas été modifiés, et l'expérience décisive n'a pas été relancée.

**Contrôles après chaque tâche :**
- **Journal du scellé :** `wc -l < outputs/seal_log.jsonl` donne `12` à chaque fois.
- **Verrou :** `seal.check_lock()` répond « verrou intact ».

## Bilan

| Tâche | État | Tests après la tâche | Commit |
| --- | --- | --- | --- |
| 1. Solveur et tolérances dans le README | Faite | 313 passed | `4f54782` |
| 2. PR-AUC par famille | Faite sur le train. **Impossible sur le test scellé** sans le relire | 317 passed | `949950d` |
| 3. Clopper-Pearson sur le FPR | Faite (scellé et CV) | 319 passed | `886a004` |
| 4. `run_info.json` des scripts 11 et 13 | Faite, ajout pour l'avenir et reconstitution a posteriori | 321 passed | `b7ee6f4` |
| 5. Constat sur le mode `ls` | Faite : non conforme (κ² absent) | Document seul, aucun test touché | `aa5f4fd` |
| 6. Régénération sur un dossier vide | Faite | Documentation seule | `30dd271` |
| 7. Figures de la présentation | Faites, 8 figures | Exécuté juste avant le commit, nombre non conservé : **non vérifié** | `b55389f` |

Rien n'est poussé sur GitHub.

## 1. Solveur, tolérances, statuts

- **Commande :** `python -c "import clarabel; s = clarabel.DefaultSettings(); ..."`.
- **Sortie :** `max_iter 200`, `tol_gap_abs 1e-08`, `tol_gap_rel 1e-08`, `tol_feas 1e-08`, `tol_ktratio 1e-06`, `reduced_tol_gap_abs 5e-05`, `reduced_tol_feas 0.0001`, `clarabel 0.11.1`, `cvxpy 1.9.3`.
- **Code :** il appelle Clarabel sans options, donc avec les valeurs par défaut.
- **Statut des modèles gelés** (attribut `status_`, relu dans les pickles) : `Counter({'optimal': 16, None: 2})`. La forêt aléatoire et STIDE n'ont pas de statut, et `ls` est résolu en forme fermée.
- **Ajustements non optimaux** relevés dans les expériences : 28 (Monte Carlo v2), 2 (`class_cal`), 1 (haute dimension), 12 plis (CV de représentation).
- **Où c'est écrit :** `README.md`, section « Solveur, tolérances et graines ».

## 2. PR-AUC par famille

- **Le test scellé n'est pas possible :** l'étape 13 n'a enregistré que des agrégats (`outputs/final/par_modele.csv`, `par_famille.csv`…), pas de score par trace. Une PR-AUC scellée exigerait de relire le scellé ou son cache. Comme demandé, rien n'a été fait de ce côté.
- **Ce qui est fait :** la PR-AUC par famille sur le train, à partir des scores hors pli déjà enregistrés (`outputs/results_v2/raw.jsonl`).
  - L'AP est calculée dans chaque pli, car l'échelle des scores change d'un pli à l'autre, puis moyennée.
  - L'IC est un bootstrap percentile par groupes, sur 2000 tirages avec graine fixe.
  - Une implémentation vectorisée de l'AP est testée égale à `sklearn` sur des données avec égalités.
- **Commande :** `python -W ignore scripts/15_extra_metrics.py` (2 min 17 s). Sortie dans `outputs/extra_metrics/pr_auc_par_famille.csv`.

| Modèle (PR-AUC, toutes familles) | Valeur |
| --- | --- |
| Forêt aléatoire | 0,989 |
| ls (provisoire) | 0,950 |
| class gaussien p = 0,90 | 0,948 |
| SVM linéaire | 0,946 |
| class_cal gaussien p = 0,90 | 0,924 |
| STIDE | 0,812 |

Par famille, la PR-AUC de `class_cal` (p = 0,90) va de 0,653 (Meterpreter) à 0,784 (Hydra_SSH). Celle de la forêt aléatoire va de 0,896 à 0,974.

## 3. Borne de Clopper-Pearson sur le FPR

- **Méthode :** borne supérieure unilatérale à 95 %, calculée sur les comptes déjà publiés : 3372 normales scellées (`fpr_seuil` de `outputs/final/par_modele.csv`), et CV du train (`outputs/results_v2/raw.jsonl`).
- **Test ajouté :** 0 fausse alarme sur 299 cas donne une borne sous 1 %, sur 298 au-dessus, conformément au guide (1 − δ^(1/n)).
- **Sortie :** `outputs/extra_metrics/fpr_clopper_pearson.csv`.

| Jeu | Modèle | Fausses alarmes / normales | FPR | Borne supérieure à 95 % |
| --- | --- | --- | --- | --- |
| Test scellé | Forêt aléatoire | 266 / 3372 | 0,0789 | 0,0869 |
| Test scellé | STIDE | 156 / 3372 | 0,0463 | 0,0527 |
| Test scellé | SVM (seuil défectueux) | 323 / 3372 | 0,0958 | 0,1045 |
| Train, CV | class_cal p = 0,90 | 8 / 667 | 0,0120 | 0,0215 |
| Train, CV | SVM | 7 / 833 | 0,0084 | 0,0157 |
| Train, CV | Forêt aléatoire | 11 / 833 | 0,0132 | 0,0218 |

**Remarque sur la dépendance, écrite dans le CSV :** la borne suppose des traces indépendantes. ADFA-LD n'a pas d'identifiant de session, et 75 des 833 normales du train sont des doublons exacts. Avec des traces dépendantes, la taille effective est plus petite et la borne est optimiste. Pour les modèles linéaires, le FPR scellé décrit seulement le seuil défectueux de l'étape 13.

## 4. Traçabilité des scripts 11 et 13

- **Vérification préalable :** `json.load(open('docs/prereg.lock.json'))['fichiers']` ne contient aucun script ni `outputs/final/`. L'ajout ne change donc aucun hash gelé.
- **Pour l'avenir :** `11_freeze.py` écrit `outputs/freeze/run_info.json` après le verrou (dans `outputs/`, ignoré par git), avec une nouvelle option `--config`. `13_final_eval.py --final` écrit `outputs/final/run_info.json`. `write_run_info` ajoute désormais un champ `date`.
- **Pour les exécutions réelles du 2026-11-28,** qui n'avaient rien écrit : `python scripts/18_posthoc_run_info.py` produit `outputs/freeze/run_info_a_posteriori.json` et `outputs/final/run_info_a_posteriori.json`.
  - Ils contiennent les commits des tags (`prereg-v1` = `8e331f9`, `final-v1` = `a8f6bb6`), la date d'ouverture lue dans le journal (`2026-11-28T13:43:47`), le hash du cache, la graine et les versions.
  - Ils sont étiquetés « reconstitué a posteriori » : les versions sont celles d'aujourd'hui, et la durée n'a pas été mesurée.

## 5. Mode `ls`

**Non conforme** au §1.3 du rapport de TP : le facteur κ² devant wᵀΣw manque, ce qui revient à κ = 1. Détail dans `docs/LS_PSVC_CONSTAT.md`. Le code n'est pas corrigé.

## 6. Reproductibilité

Commandes et comparaison dans `README.md`, section « Régénérer les jeux de données et les modèles ». Les 5 scripts ont été lancés dans un dossier vide du scratchpad : `rc=0`, 5 min 20 s.

- **Identiques :** les 5 fichiers de `outputs/datasets` (`True` octet par octet), les 6 matrices (aucune différence), le split, les groupes, la short-list, et la forêt aléatoire et STIDE (même SHA-256).
- **Différents :** les seuils de tous les modèles linéaires (par exemple `class_cal` p = 0,90 : 36,64 → 9,73), du fait de la correction du seuil.
  - **Configuration choisie différente :** `class` p = 0,90 (|Δw| max 2,59), `hybrid`, `ls`, et `class` Cantelli p = 0,80, qui passe de OK à ABSTENTION.
  - **Ailleurs :** w et b sont identiques à 0 près.
- **Non régénérables :** `class_cal_tampon` (il demanderait une nouvelle ouverture d'exploration), le journal du scellé, `outputs/final*`, `outputs/exploration/`, et les résultats de l'étape 3.
- **Pour reproduire exactement les modèles gelés :** le code du tag `prereg-v1`. Non vérifié en pratique : il faudrait sortir de la branche de travail.

## 7. Figures

`docs/figures/`, 8 PNG à 300 dpi, générés par `python scripts/19_figures.py`. Les légendes et les sources des chiffres sont dans `docs/figures/INDEX.md`, et les couleurs sont fixes par modèle.

| Figure | Contenu |
| --- | --- |
| `H1_S_normal_scelle.png` | S_Normal scellé et IC face au seuil de 0,87 |
| `H2_cantelli_infaisable.png` | δ_ho face à κ gaussien et Cantelli, pour les 6 modèles `class_cal` gelés |
| `H3_decalage.png` | S_Normal sur le train hors pli, l'exploration et le scellé |
| `H4_defaut_seuil.png` | Seuil gelé de 36,6, hors de la distribution des scores du train |
| `H5_tampon_infaisable.png` | δ_ho face à κ′ |
| `taux_TPR_FPR.png` | TPR et FPR avec IC, en CV et sur le scellé (forêt aléatoire et STIDE) |
| `comparaison_baseline_SVM.png` | Rappel à FPR 1 % et PR-AUC face au SVM et aux autres baselines |
| `couverture_contrainte_de_chance.png` | S contre p en simulation, avec les points réels ADFA-LD |

## Remarques

- **Fichiers supprimés hors de mon travail :** `CLAUDE.md` et `PLAN_CODE.md` apparaissent supprimés dans la copie de travail. Ce n'est pas moi : je n'y ai pas touché, et rien de cela n'est commité. Ils se restaurent avec `git restore CLAUDE.md PLAN_CODE.md`.
- **Modification hors de mon travail :** `docs/RAPPORT_FINAL.md` est modifié dans la copie de travail. Je ne l'ai pas commité.
- **Fichier non suivi :** `docs/AUDIT_AVANT_RAPPORT.md`, laissé tel quel comme demandé.
