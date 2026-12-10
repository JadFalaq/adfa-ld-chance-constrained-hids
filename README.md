# HIDS probabiliste sur ADFA-LD

SVM à contrainte de chance pour la détection d'intrusion hôte, sur les traces d'appels système d'ADFA-LD.
Projet du cycle ingénieur en intelligence artificielle de l'ENSIAS, encadré par le Pr. Abdellatif El Afia.

## Le projet en bref

**Question.** Un SVM à contrainte de chance promet que la marge d'une nouvelle trace atteint 1 avec une probabilité au moins égale à un niveau visé `p`. Cette garantie, établie sur l'entraînement, tient-elle sur de nouvelles traces d'ADFA-LD ?

**Hypothèse principale (H1),** écrite et verrouillée avant le test : pour le modèle principal à `p = 0,90`, la part des traces normales dont la marge atteint 1 vérifie `S_Normal ≥ 0,87`.

**Démarche.**
1. **Volet devoir** (étapes 0 à 3) : audit des données, comptes de n-grammes, classifieurs de référence, intervalles de confiance et analyses de sensibilité.
2. **Modèles.** Contrainte de chance par classe réécrite en cône de second ordre (SOCP), avec deux règles : gaussienne `κ = Φ⁻¹(p)` et Cantelli `κ = √(p/(1−p))`. Le modèle principal, `class_cal`, apprend la direction sur une moitié de l'entraînement et calibre la marge sur l'autre. Il s'abstient si la séparation mesurée ne dépasse pas κ.
3. **Théorie.** Le problème admet une solution non nulle si et seulement si l'indice de séparation vérifie `δ* > κ`. La preuve est dans le rapport, avec les équivalences gaussienne et de Cantelli et un contre-exemple.
4. **Simulation.** Monte Carlo sur cinq lois de comptes : gaussienne, Poisson, binomiale négative, Dirichlet-multinomiale et ZINB.
5. **Données réelles.** Représentation, tests sur les comptes, diagnostics des scores, distances entre lois.
6. **Protocole confirmatoire.**
   - Validation croisée imbriquée groupée, sans fuite entre plis.
   - Pré-enregistrement des hypothèses H1 à H5, puis gel des modèles et verrouillage par SHA-256 (tag `prereg-v1`).
   - Ouverture unique d'un test scellé de 3372 traces normales et 241 attaques (tag `final-v1`).

**Résultats** (détail dans le rapport) :

| | Résultat |
| --- | --- |
| H1 | **Non démontrée.** `S_Normal = 0,834`, IC à 95 % [0,821 ; 0,847], sous le seuil de 0,87. |
| H3 | Le décalage de distribution vu sur la moitié d'exploration **se réplique** sur le test scellé (0,913 → 0,826 → 0,834). Il se concentre dans les traces sans appel rare. |
| H2, H5 | Non évaluables : la règle de Cantelli et la variante tampon s'abstiennent, comme le prédit `δ* > κ`. |
| H4 | Non interprétable, à cause d'un défaut de seuil découvert après l'ouverture. Il est consigné, et le code est corrigé, sans rouvrir le test. |
| Simulation | La condition `δ* > κ` prédit l'abstention sur 12 111 répétitions simulées. |
| Détection seule | La forêt aléatoire domine : rappel à FPR 1 % de 0,828, contre 0,525 pour le SVM linéaire et 0,474 pour `class_cal`. |

Ces résultats sont négatifs, et rapportés comme tels. Aucune supériorité sur l'état de l'art n'est revendiquée.

## Organisation du dépôt

| Chemin | Contenu |
| --- | --- |
| `src/hids/` | Bibliothèque : données et n-grammes (`data`, `ngrams`, `features`), modèles SOCP (`models`, `feasibility`), simulation (`simulate`, `montecarlo*`), évaluation (`evaluate`, `metrics_discrete`), baselines (forêt aléatoire, STIDE), porte d'accès au test (`seal`). |
| `scripts/` | Une étape par script, numérotée de `00_audit_data.py` à `19_figures.py`. Chaque script accepte `--config` et écrit un `run_info.json`. |
| `tests/` | 322 tests automatisés (pytest), avec une mini-arborescence synthétique. |
| `config.yaml` | Graines et paramètres. |
| `docs/` | Rapport, pré-enregistrement, journal, écarts au plan et figures (voir « Où sont les résultats »). |
| `run.py`, `Makefile` | Points d'entrée (`make smoke`, `make reproduce`). |

## Reproduire

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
make smoke       # mini-arborescence synthétique, tests/data_mini/
make reproduce   # tout le train et les simulations ; le test scellé n'est jamais rouvert
```

Les données `ADFA-LD/` ne sont pas versionnées ; le dossier doit contenir `Attack_Data_Master`, `Training_Data_Master` et `Validation_Data_Master`.
L'étape 3 et la partie F, qui ont déjà consulté le test une fois, ne sont pas relancées par `make reproduce`.

## Solveur, tolérances et graines

- **Solveur :** Clarabel 0.11.1, appelé via cvxpy 1.9.3 (`problem.solve(solver=cp.CLARABEL)`, dans `src/hids/models.py`, `feasibility.py` et `extensions.py`). Aucune option n'est passée : ce sont les valeurs par défaut de la bibliothèque, lues dans `clarabel.DefaultSettings()`.

  | Paramètre | Valeur par défaut |
  | --- | --- |
  | `max_iter` | 200 |
  | `time_limit` | aucune (inf) |
  | `tol_gap_abs`, `tol_gap_rel`, `tol_feas` | 1e-8 |
  | `tol_infeas_abs`, `tol_infeas_rel` | 1e-8 |
  | `tol_ktratio` | 1e-6 |
  | `reduced_tol_gap_abs`, `reduced_tol_gap_rel` | 5e-5 |
  | `reduced_tol_feas`, `reduced_tol_ktratio` | 1e-4 |
  | `equilibrate_enable` | True |

  Les seuils `reduced_*` sont ceux qui produisent le statut `optimal_inaccurate`. Le code refuse ce statut (`_check_status`), sauf pour l'analyse de sensibilité de l'étape 6c (`allow_inaccurate=True`).
- **Statut des modèles gelés** (`outputs/models/`, attribut `status_`) : 16 modèles portent un statut, tous `optimal`. 15 sont résolus par Clarabel, et le mode `ls` est résolu en forme fermée, sans solveur. La forêt aléatoire et STIDE n'ont pas de statut. Les 7 modèles en ABSTENTION sont aussi `optimal` : l'abstention est une décision du modèle, pas un échec du solveur.
- **Ajustements non optimaux dans les expériences** (exclus et comptés) : 28 sur 17 280 (Monte Carlo v2, `outputs/montecarlo/fits.json`), 2 sur 7 560 (`outputs/montecarlo_cal/verdict.json`), 1 (`outputs/montecarlo_hd/verdict.json`), 12 plis sur 4 680 (`outputs/representation_cv/folds.csv`).
- **Graines :** `seed: 42` et `d11_split_seed: 1101` dans `config.yaml`. Toutes les graines aléatoires dérivent de `seed` par `numpy.random.SeedSequence` sur une clé (`key_rng` dans `src/hids/montecarlo.py`). Les résultats ne dépendent ni de l'ordre d'exécution, ni du nombre de processus, ni de `PYTHONHASHSEED` (tests dédiés).

## Régénérer les jeux de données et les modèles

Commandes testées le 2026-12-10 dans un dossier vide (`--outputs <dossier>`), en 5 min 20 s :

```bash
python scripts/02_build_datasets.py --n 3 5 7 --outputs <dossier>
python scripts/07a_split.py --outputs <dossier>
python scripts/07a_groups.py --outputs <dossier>
python scripts/07b_representation_cv.py --processes 8 --outputs <dossier>
python scripts/12_train_real.py --processes 8 --outputs <dossier>
```

**Résultat de la comparaison avec `outputs/` :**
- **Identiques :** `outputs/datasets` (métadonnées et colonnes octet par octet, matrices creuses égales pour n = 3, 5, 7), le split D11, les groupes, la short-list, et les modèles forêt aléatoire et STIDE (même SHA-256).
- **Différents, et c'est attendu :** les seuils à FPR 1 % de tous les modèles linéaires, depuis la correction du seuil (exprimé dans l'unité de chaque modèle). Le critère de sélection interne en dépend : la configuration choisie change donc pour `class` gaussien p = 0,90, `hybrid`, `ls` et `class` Cantelli p = 0,80, et leurs coefficients changent aussi. Pour les autres modèles linéaires, w et b sont identiques, seul le seuil change.
- **Pour reproduire exactement les modèles gelés,** utilisez le code du tag `prereg-v1` (`git checkout prereg-v1`, puis les mêmes commandes). Les SHA-256 des pickles restent propres à l'environnement : ils sont vérifiés dans `docs/prereg.lock.json` pour les fichiers d'origine.

**Ce qui ne se régénère pas :**
- `class_cal_tampon` : il dépend de la moitié d'exploration. Le recréer dans un dossier vide demanderait une nouvelle ouverture du test, refusée par principe (`scripts/12b_exploration.py` ne rejoue que la sauvegarde existante).
- `outputs/seal_log.jsonl`, `outputs/final/`, `outputs/final_cache/` et `outputs/exploration/` : ils consignent des ouvertures uniques du test.
- Les résultats de l'étape 3 (test du devoir) : un nouvel accès `assignment` est refusé par le code.

## État du test

Tout accès au test passe par `hids.seal.load_test` et s'écrit dans `outputs/seal_log.jsonl`.

- Le test du devoir a été ouvert à l'étape 3, et 1000 normales de validation l'ont été en exploration (partie F).
- Le test scellé (3372 normales et les dossiers d'attaque 8 à 10) a été ouvert une seule fois, le 2026-11-28, après le gel du pré-enregistrement (tag `prereg-v1`). Résultats : `docs/results_final.md`, tag `final-v1`.
- Une nouvelle ouverture est refusée par le code. `docs/prereg.md` garde le bandeau « PROPOSÉ » de sa rédaction, car il est verrouillé par SHA-256 ; l'approbation est dans `docs/USER_APPROVAL.txt`.

## Où sont les résultats

- `docs/rapport/rapport.pdf` : **rapport scientifique en PDF, à lire en premier** (source LaTeX et bibliographie dans le même dossier).
- `rapport_ADFA_Jad_Falaq.pdf` : copie du rapport PDF à la racine.
- `SVM à contrainte de chance sur ADFA-LD.pdf` : présentation de soutenance (15 diapositives, 15 minutes).
- `docs/RAPPORT_FINAL.md` : rapport final détaillé, en Markdown.
- `docs/figures/` : figures de la présentation (300 dpi) et leur index.
- `docs/CODE_FINAL.md` : bilan de la finalisation du code.
- `docs/LS_PSVC_CONSTAT.md` : constat sur le mode `ls`, provisoire (facteur κ² absent).
- `docs/results_final.md` : toutes les lignes de l'expérience décisive.
- `docs/assignment_report.md` : volet devoir (classifieurs, IC, analyses de sensibilité).
- `docs/RESULTATS_INDEX.md` : chaque résultat, avec son statut (confirmatoire, exploratoire ou descriptif).
- `docs/LOG.md` : journal, avec les résultats défavorables à égalité avec les favorables.
- `docs/DEVIATIONS.md` : écarts au plan et critères mal posés.
- `docs/DECISIONS_A_VALIDER.md` : décisions à valider.
- `docs/RAPPORT_AUTONOME.md` : bilan du mode autonome.
- `docs/prereg.md` et `docs/prereg.lock.json` : pré-enregistrement et son verrou.

Les fichiers générés (`outputs/`, dont les jeux de données du devoir et les modèles gelés) ne sont pas versionnés : ils se régénèrent avec les scripts, sauf les modèles gelés, dont seuls les SHA-256 figurent dans `docs/prereg.lock.json`.
