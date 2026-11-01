# PLAN_CODE.md — HIDS probabiliste sur ADFA-LD : plan de réalisation du code

Version 2 du 2026-11-01 (mise à jour après l'étape 0 : effectifs mesurés en section 1.3, décisions D5 et D9 ajustées, 4372 normales de validation). À placer à la racine du workspace VS Code, à côté de `run.py`, en remplaçant la version 1.

**Deux volets, un seul code.**
- **Volet A, le devoir (PDF)** : n-grammes 3/5/7, top 30 %, jeux train/test, classifieurs. Étapes 0 à 3.
- **Volet B, la recherche (les 20 points)** : SVM à contrainte de chance sur des comptes d'appels système. Étapes 4 à 16. Il réutilise les features du volet A.

---

## 0. Mode d'emploi

1. Une étape = une session Claude Code neuve (`/clear`) = un commit git `etape-N : titre`.
2. Collez le prompt de l'étape. Vérifiez vous-même le « critère de fin » en lançant la commande indiquée, sans vous fier au « c'est fait » de l'agent.
3. Revenez me donner la « sortie à me renvoyer ». Je valide et j'ajuste le prompt suivant. **Les prompts des étapes 7 à 16 sont provisoires** : ils dépendent des chiffres réels (nombre de features, rang de Σ, etc.).
4. Si un test échoue, ne demandez jamais à l'agent d'assouplir le test. Demandez-lui d'abord d'expliquer l'écart.
5. L'étape 0 crée `CLAUDE.md` à partir de la section 4 : l'agent relit ainsi les règles à chaque session.

| Étape | Titre | Volet | Dépend de | Touche au test |
| --- | --- | --- | --- | --- |
| 0 | Socle du projet et audit des données | A | rien | non |
| 1 | Comptage des n-grammes (+ comparaison à run.py) | A | 0 | non |
| 2 | Top 30 %, jeux train/test, garde-fou du test | A | 1 | non (écrit seulement) |
| 3 | Classifieurs du devoir et évaluation | A | 2 | oui, purpose=assignment |
| 4 | Simulateur de comptes et moments | B | 0 | non |
| 5 | Les classifieurs à contrainte de chance | B | 4 | non |
| 6 | Monte Carlo séparé | B | 5 | non |
| 7 | Représentation de recherche et moments réels | B | 2, 5 | non |
| 8 | Modèles de comptage (Poisson, NB, ZINB) | B | 2 | non |
| 9 | Normalité des scores, Mahalanobis, ellipse | B | 5, 7 | non (scores hors-échantillon du train) |
| 10 | Métriques discrètes et divergences | B | 2 | non |
| 11 | Pré-enregistrement et scellement | B | 6 à 10 | non |
| 12 | Entraînement réel et baselines à budgets égaux | B | 11 | non |
| 13 | Expérience décisive | B | 12 | oui, purpose=final |
| 14 | Extensions | B | 13 | oui, exploratoire |
| 15 | Validité externe LID-DS | B | 13 | autre jeu |
| 16 | Rapport, traçabilité, reproduction | B | tout | non |

---

## 1. Audit de l'existant

### 1.1 Arborescence reçue (capture d'écran)

| Élément | Contenu observé | Rôle |
| --- | --- | --- |
| `ADFA-LD/ADFA-LD/` | `Attack_Data_Master`, `Training_Data_Master`, `Validation_Data_Master` | données, **lecture seule** |
| `TRAINING/` | `ATTACK-1` à `ATTACK-6`, `NORMAL` | sorties de `run.py` : listes top 30 % par classe |
| `VALIDATE/` | `Adduser3/5/7.txt`, `Hydra_FTP…`, `Hydra_SSH…`, `Java_Meterpreter…`, `Meterpreter…`, `Web_Shell…` | sorties de `run.py` : test des attaques, sans libellé ni en-tête. Les `3.txt`, `5.txt`, `7.txt` du Normal sont absents de la capture : exécution incomplète ou fichiers supprimés, à vérifier |
| `Question Statement Assignment.pdf` | énoncé | spécification du volet A |
| `run.py` | script de 340 lignes | référence partielle |

Les chemins de `run.py` (`ADFA-LD/Attack_Data_Master/...`) sont relatifs au workspace : la racine des données est donc `./ADFA-LD`.

### 1.2 Verdict sur `run.py` (comportements testés par exécution, pas seulement lus)

| Constat | Gravité | Détail |
| --- | --- | --- |
| 5-grammes et 7-grammes exacts | OK | identiques à un comptage brut sur 300 traces aléatoires |
| 3-grammes faux sur toutes les traces | **bloquant** | le dernier 3-gramme du fichier manque et le 3-gramme de position L−5 est compté deux fois. Exemple : trace `a…j` (L=10), `hij` absent et `fgh` compté 2 fois |
| Trace de moins de 7 appels | moyen | `calculateResidual` ajoute la clé vide `()` aux compteurs |
| Features stockées comme `set` de paires (n-gramme, fréquence) | **bloquant** | un même n-gramme présent dans deux classes avec des fréquences différentes donne deux colonnes. L'ordre des colonnes change d'une exécution à l'autre (hash de chaînes aléatoire, vérifié) et n'est écrit nulle part : impossible d'aligner un jeu d'entraînement avec un jeu de test |
| Jeu d'entraînement (tâche 5 du PDF) jamais généré | **bloquant** | le script n'écrit que les listes top 30 % et le test. Pas de matrice train, pas de libellé de classe |
| `glob` non trié | moyen | les égalités de fréquence sont départagées selon l'ordre du système de fichiers |
| Split 1 à 7 / 8 à 10 écrit en dur, chemins relatifs, aucun test | faible | acceptable pour 10 dossiers par attaque, mais fragile |
| Arrondi du top 30 % par défaut (`int(0.3*n)`) | OK | identique à l'énoncé (30 % de 11 = 3) |
| Logique des résiduels pour les 5-grammes, split 7/3 par dossier | OK | correct |

**Décision.** Ne pas construire dessus. `run.py` reste intact en lecture seule, comme point de comparaison : à l'étape 1, 5-grammes et 7-grammes doivent coïncider exactement avec le nouveau code, et l'écart sur les 3-grammes doit être exactement celui décrit ci-dessus. Le format de `run.py` (une colonne texte par feature, une ligne par trace) risque d'être énorme pour les 7-grammes, dont le nombre de features n'est pas encore mesuré : le nouveau code stocke des matrices creuses.

### 1.3 Faits mesurés à l'étape 0 (audit des données)

| Classe | Traces | Train (dossiers 1 à 7) | Test (dossiers 8 à 10) | Plus gros dossier de test |
| --- | --- | --- | --- | --- |
| Adduser | 91 | 56 | 35 | 22 (Adduser_9) |
| Hydra_FTP | 162 | 115 | 47 | 22 (Hydra_FTP_9) |
| Hydra_SSH | 176 | 117 | 59 | 28 (Hydra_SSH_9) |
| Java_Meterpreter | 124 | 84 | 40 | 15 (Java_Meterpreter_9) |
| Meterpreter | 75 | 55 | 20 | 8 (Meterpreter_10) |
| Web_Shell | 118 | 78 | 40 | 16 (Web_Shell_10) |
| **Attack regroupé** | 746 | **505** | **241** | |
| **Normal** | 5205 | **833** | **4372** | |

- **4372, pas 4373.** `Validation_Data_Master` contient 4373 fichiers dont un `.DS_Store`, ignoré. L'énoncé du PDF compte vraisemblablement ce fichier caché. La valeur retenue partout est 4372.
- **Traces du train :** toutes ont au moins 75 appels, aucun fichier vide, donc la garde « moins de n appels » est purement défensive. L'alphabet du train compte 150 appels distincts, numérotés de 1 à 340.
- **Test très déséquilibré :** 241 attaques (5,2 %) contre 4372 normales.
- **Corrélation intra-dossier :** les 241 attaques de test viennent de 18 dossiers (3 par famille). Si les traces d'un même dossier sont très corrélées, la taille effective se rapproche de 18 ; si elles sont indépendantes, de 241.
- **Largeur des IC exacts par trace (p̂ = 0,90, avant correction de grappe) :** ±0,009 pour 4372 traces, ±0,040 pour 241, ±0,085 pour 59, ±0,152 pour 20.

**Conséquences pour la suite.**
1. Un écart de 0,03 (δ de D9) ne se détecte que sur la classe Normal. Sur Attack, la puissance sera calculée à l'étape 11 avant gel, et « non concluant » est une conclusion admise.
2. Par famille d'attaque : résultats descriptifs, sans bootstrap par grappes (3 grappes seulement).
3. La classe Attack n'a que 505 traces d'entraînement : Σ_Attack a un rang d'au plus 504. K de l'ordre de 100 ou moins (D5).
4. Une représentation « unigramme » (150 comptes d'appels) devient un candidat naturel pour X, en plus des n-grammes sélectionnés (étape 7).
5. Adduser_9, Hydra_FTP_9 et Hydra_SSH_9 pèsent entre 47 % et 63 % du test de leur famille : à garder en tête pour les IC.

---

## 2. Périmètre : les 20 points de la liste et leur code

| Point | Sujet | Étape(s) | Module(s) |
| --- | --- | --- | --- |
| 1 | Socle : hypothèses, primal robuste, exact / suffisant / heuristique | 5 (primal), hors code (théorie) | `models.py` |
| 2 | Séquence d'appels vers vecteur aléatoire X | 2, 7 | `ngrams.py`, `features.py` |
| 3 | Contrainte P[y(wᵀX+b) ≥ 1−ξ] ≥ p, gaussien exact, borne suffisante | 5, 6 | `models.py`, `montecarlo.py` |
| 4 | Comparaison gaussien, Cantelli, SVC, LS-PSVC | 5, 6, 12, 13 | `models.py` |
| 5 | Covariance, Mahalanobis, ellipse contre chance margin, gaussianité | 7, 9 | `moments.py`, `diagnostics.py` |
| 6 | Primal SOCP/QP, dual, KKT, équivalence | 5 | `models.py` |
| 7 | Risque de marge, Robust PAC, unité indépendante, distribution des marges | 9, 13 | `evaluate.py` |
| 8 | μ, Σ sur le train, Monte Carlo séparé, fréquence de satisfaction, FPR, rappel | 4, 6, 7, 13 | `moments.py`, `montecarlo.py` |
| 9 | Extensions : incertitude de sortie, contamination, Σ mal conditionnée | 14 | `extensions.py` |
| 10 | Le gain probabiliste survit-il à des comptes non gaussiens | 6, 13 | `montecarlo.py`, `evaluate.py` |
| 11 | Livrable : équations, protocole Python, tables, figures, IC, test de réfutation | 16 | `report.py` |
| 12 | Overlap, VDM, information mutuelle, coût d'édition | 10 | `metrics_discrete.py` |
| 13 | JS, Hellinger, KL lissée, bruit contre action malveillante | 10 | `metrics_discrete.py` |
| 14 | Antériorité : matrice de références | hors code | |
| 15 | H0/H1 pré-enregistrés, effet minimal, critères d'abandon | 11 | `seal.py`, `docs/prereg.md` |
| 16 | Comparaison loyale et traçabilité | 12, 16 | `baselines.py`, `report.py` |
| 17 | Poisson, binomiale négative, surdispersion, zéros, longueur | 8 | `counts_tests.py` |
| 18 | Contrainte de chance pour comptes : borne à moments contre gaussien | 5, 6 (Chernoff optionnel) | `models.py`, `montecarlo.py` |
| 19 | Expérience décisive : fréquence de violation, couverture des IC, appels rares | 13 | `evaluate.py` |
| 20 | Validité externe LID-DS | 15 | `lid_ds.py` |

**Hors code** (déjà couvert par le dossier de recherche ou à rédiger) : preuves, matrice de littérature (point 14), rédaction du rapport.

---

## 3. Décisions de conception à figer

| ID | Décision | Défaut recommandé | À figer avant |
| --- | --- | --- | --- |
| D1 | Split des attaques | dossiers 1 à 7 en train, 8 à 10 en test (comme `run.py`). Option `random` avec seed | étape 1 |
| D2 | Classes | 7 classes (6 attaques + Normal) pour le devoir. Binaire Normal contre Attack pour la recherche. Leave-one-family-out pour la généralisation | étape 2 |
| D3 | Égalités et arrondi | fichiers triés, égalités départagées par ordre lexicographique numérique, top 30 % arrondi à l'inférieur | étape 1 |
| D4 | Union des features | classes d'attaque par ordre alphabétique puis Normal, dédoublonnage par n-gramme, fichier des colonnes sauvegardé | étape 2 |
| D5 | Dimension de la recherche | 30 % des n-grammes donne des milliers de colonnes, alors que Σ estimée a un rang d'au plus 832 (Normal, 833 traces) et 504 (Attack, 505 traces). Réduction à K dans {20, 50, 100, 200} par information mutuelle sur le train (K = 200 donne seulement 2,5 traces par dimension côté Attack : régularisation forte), plus la représentation « unigramme » à 150 comptes. Régularisation de Σ. K choisi par validation croisée du train | étape 11 |
| D6 | Modèle probabiliste | `class` (primaire) : μ_y, Σ_y estimés sur le train, la garantie porte sur une **nouvelle** trace de la classe y. `point` (secondaire) : μ_i = x_i, Σ_i = Σ_{y_i}, la garantie porte sur des re-tirages autour de x_i, pas sur de nouvelles traces. `hybrid` : hinge par point + blocs de classe | étape 5 |
| D7 | Fréquence de satisfaction S(p) sur données réelles | fraction des traces de test de classe y telles que y(wᵀx+b) ≥ 1−ξ_y, ξ_y étant le slack de classe appris. IC par bootstrap par grappes | étape 11 |
| D8 | LS-PSVC | définition provisoire (section étape 5). **À remplacer par celle de votre cours dès que vous la fournissez** | étape 5 |
| D9 | Seuils du protocole | p dans {0,80 ; 0,90 ; 0,95}, δ = 0,03, Δ = 0,05, FPR cible 1 %. Ce sont mes propositions : à valider ou changer. Voir 1.3 : δ = 0,03 n'est testable que pour la classe Normal (4372 traces) ; pour Attack (241 traces, 18 dossiers) la puissance est calculée à l'étape 11 et « non concluant » est admis | étape 11 |
| D10 | Test scellé | `Validation_Data_Master` + dossiers 8 à 10 de chaque attaque. Aucun choix du volet B ne s'appuie sur les résultats de test de l'étape 3 | étape 2 |

**Remarque sur D6.** Cette décision affine les sections 3, 4 et 9 du dossier de recherche, qui décrivaient des contraintes par point. Avec une seule observation par trace, le mode `class` est celui qui donne une garantie testable sur de nouvelles traces.

---

## 4. Règles permanentes (copiées dans `CLAUDE.md` à l'étape 0)

1. `ADFA-LD/`, `run.py`, `TRAINING/`, `VALIDATE/` et `PLAN_CODE.md` sont en **lecture seule**. Tout ce qui est généré va dans `outputs/` (ignoré par git), reproductible par script.
2. **Fit sur le train uniquement** : n-grammes retenus, features, information mutuelle, VDM, μ, Σ, hyperparamètres, seuils.
3. Tout accès aux jeux de test passe par `hids.seal.load_test(purpose)`. Il consigne l'accès dans `outputs/seal_log.jsonl`. Les purposes sont `assignment` (volet A), `final` (étape 13, après verrouillage de l'étape 11) et `exploratory`.
4. L'**unité indépendante est la trace** (`trace_id` stable). Les découpages se font par trace, jamais par fenêtre. Les validations croisées sont groupées : groupe = dossier d'attaque, ou trace pour le Normal. Les incertitudes utilisent un bootstrap par grappes.
5. Reproductibilité : seed unique dans `config.yaml`, `numpy.random.default_rng` uniquement, tri explicite partout (aucune dépendance à `PYTHONHASHSEED` ni à l'ordre de `glob`), dépendances figées dans `requirements.txt`.
6. `pathlib` partout, aucun chemin absolu, compatible Windows et Linux.
7. Les formules se testent d'abord : exemples de l'énoncé, comptage brut de référence, Monte Carlo. On n'assouplit jamais un test sans le dire.
8. Les résultats défavorables ou nuls sont écrits dans `docs/LOG.md` à égalité avec les favorables.
9. Chaque script CLI accepte `--config`, écrit dans `outputs/<étape>/`, imprime un résumé court (pas de dump de matrices) et écrit `run_info.json` (hash git, versions, seed, durée).
10. Matrices creuses pour les n-grammes. Pas de CSV dense au-delà de 2 000 colonnes.
11. Pas de nouvelle dépendance sans l'annoncer.
12. Python : toujours utiliser le `.venv` du projet (`source .venv/bin/activate`). `.venv/`, `/ADFA-LD/`, `TRAINING/`, `VALIDATE/` et `outputs/` sont ignorés par git.

---

## 5. Architecture cible

```text
ADFA-LD/                         (workspace)
├─ ADFA-LD/                      données (lecture seule)
├─ run.py  TRAINING/  VALIDATE/  hérités (lecture seule)
├─ PLAN_CODE.md  CLAUDE.md  config.yaml  requirements.txt
├─ src/hids/
│   ├─ data.py              liste des traces, split, trace_id
│   ├─ ngrams.py            comptage, comptage brut de référence, top-fraction
│   ├─ features.py          matrices de features, fenêtres, réduction à K colonnes
│   ├─ seal.py              garde-fou du test et verrou de pré-enregistrement
│   ├─ simulate.py          lois gaussienne, Poisson, NB, Dirichlet-multinomiale, ZINB
│   ├─ moments.py           μ, Σ, régularisation, conditionnement
│   ├─ models.py            SVC, SOCP gaussien, SOCP Cantelli, LS-PSVC, dual (vérification)
│   ├─ montecarlo.py        fréquence de satisfaction sous lois simulées
│   ├─ evaluate.py          métriques, Clopper-Pearson, bootstrap par grappes, bornes PAC
│   ├─ counts_tests.py      Poisson, NB, ZINB, surdispersion
│   ├─ diagnostics.py       normalité des scores, Mahalanobis, ellipse
│   ├─ metrics_discrete.py  Overlap, VDM, MI, édition, JS, Hellinger, KL lissée
│   ├─ baselines.py         STIDE, RF, SVC déterministe
│   ├─ extensions.py        incertitude de sortie, insertion d'appels, balayage de Σ
│   ├─ lid_ds.py            adaptateur de la seconde collection
│   └─ report.py            tables, figures, traçabilité
├─ scripts/                 un script CLI par étape (00_… à 16_…)
├─ tests/                   un fichier de tests par module
├─ docs/                    prereg.md, prereg.lock.json, LOG.md, assignment_report.md
└─ outputs/                 généré (ignoré par git)
```

---

## 6. Les étapes

### Étape 0 — Socle du projet et audit des données
**But.** Un projet reproductible et des chiffres réels sur les données.

~~~text
Contexte : projet HIDS sur ADFA-LD. Lis PLAN_CODE.md sections 1, 3, 4 et 5 avant de faire quoi que ce soit.

À faire :
1. Crée l'arborescence de la section 5 (dossiers + __init__.py, fichiers vides pour les modules). N'écris pas encore de logique.
2. requirements.txt : installe numpy, scipy, scikit-learn, pandas, statsmodels, cvxpy, clarabel, matplotlib, pyyaml, pytest, rapidfuzz, puis fige les versions des dépendances directes. config.yaml : data_root: ADFA-LD, seed: 42, split: first7, n_values: [3,5,7], top_frac: 0.3, p_levels: [0.8,0.9,0.95]. .gitignore : .venv/, /ADFA-LD/, TRAINING/, VALIDATE/, outputs/, __pycache__/, *.npz, .DS_Store.
3. CLAUDE.md : recopie fidèlement la section 4 de PLAN_CODE.md.
4. src/hids/data.py : `list_traces(root)` renvoie un tableau (pandas) avec, pour chaque trace : trace_id stable (ex. "Adduser_3/UAD-Adduser-3-12"), chemin relatif, classe parmi Adduser, Hydra_FTP, Hydra_SSH, Java_Meterpreter, Meterpreter, Web_Shell, Normal, dossier d'origine, split train/test selon config (Training_Data_Master = train, Validation_Data_Master = test, dossiers d'attaque numéro 1 à 7 = train, 8 à 10 = test). Fichiers triés, fichiers cachés et __MACOSX ignorés. Lève une erreur claire si un dossier attendu manque.
5. scripts/00_audit_data.py : écrit outputs/audit/audit.json et audit.md avec le nombre de traces par classe, par dossier et par split ; pour le TRAIN uniquement : longueur min / médiane / max, nombre de traces de moins de 7 appels, fichiers vides, alphabet des appels (min, max, nombre distinct) ; pour le TEST : nombre de fichiers seulement. Vérifie 833 normales train, 4372 normales validation (le dossier contient 4373 fichiers dont un .DS_Store ignoré), 10 dossiers par attaque (avertissement, pas erreur, si différent).
6. Tests pytest de data.py sur une mini arborescence synthétique en tmp_path.

Interdit : modifier run.py, TRAINING/, VALIDATE/ ou les données.
Termine par `pytest -q` puis `python scripts/00_audit_data.py` et affiche audit.md.
~~~

**Critère de fin.** `pytest -q` vert, `audit.md` généré, avertissements éventuels expliqués.
**Sortie à me renvoyer.** Le contenu de `audit.md`.
**Statut : fait.** À faire par vous après l'étape (le dossier n'est pas encore un dépôt git) :

```text
git init
# .gitignore doit contenir : .venv/  /ADFA-LD/  TRAINING/  VALIDATE/  outputs/  __pycache__/  *.npz  .DS_Store
git status --short            # ne doit lister ni .venv ni les données
git add -A
git commit -m "etape-0 : socle du projet et audit des donnees"
```

### Étape 1 — Comptage des n-grammes (PDF tâches 1 à 4)
**But.** Les fréquences de 3/5/7-grammes par classe, sur le train, avec un comptage brut comme oracle.

~~~text
Étape 1. Active le .venv du projet. Relis PLAN_CODE.md sections 1.2, 1.3, 3 et 4.

1. src/hids/ngrams.py :
   - ngrams_of(tokens, n) : n-grammes d'UNE trace, jamais à cheval sur deux fichiers.
   - count_ngrams(paths, n) : Counter, fichier par fichier puis somme. Un fichier de moins de n appels ne contribue pas (le journaliser, ne jamais produire de clé vide ; d'après l'audit aucune trace du train n'est dans ce cas, c'est une garde défensive).
   - brute_force_count(tokens, n) : version naïve de référence pour les tests.
   - format_counts(counter) : lignes "265 168 168 -->3", triées par fréquence décroissante puis par ordre lexicographique numérique des appels.
2. scripts/01_count_ngrams.py --n 3 5 7 : comptage sur les traces d'ENTRAÎNEMENT uniquement, pour chaque classe et pour l'ensemble "Attack" regroupé. Écrit outputs/ngrams/counts_train_n{n}_{classe}.txt et summary.csv (classe, n, n-grammes distincts, total d'occurrences).
3. scripts/01b_compare_legacy.py : sans modifier run.py et sans exécuter son corps, charge avec `ast` les fonctions calculate_7Grams, calcualte_Grams et calculateResidual (extraire les FunctionDef, les exécuter dans un espace de noms). Sur 200 traces d'entraînement tirées avec la seed, vérifie : 5-grammes et 7-grammes IDENTIQUES au nouveau code ; 3-grammes : l'écart est EXACTEMENT que le dernier 3-gramme du fichier manque et que le 3-gramme de position L-5 est compté deux fois. Écris le résultat dans outputs/ngrams/legacy_comparison.md.
4. tests/test_ngrams.py : l'exemple de l'énoncé (265 168 168 265 168 168 168 265 168 265 168 168 donne 265 168 168:3, 168 168 265:2, 168 265 168:3, 168 168 168:1, 265 168 265:1) ; une trace de 5 appels avec n=7 donne un Counter vide ; égalité avec brute_force_count sur 50 traces aléatoires pour n dans {3,5,7} ; résultat indépendant de l'ordre des fichiers ; (e) effectifs d'entraînement par classe conformes à l'audit : Adduser 56, Hydra_FTP 115, Hydra_SSH 117, Java_Meterpreter 84, Meterpreter 55, Web_Shell 78, Normal 833, soit 505 attaques regroupées.

Contraintes : données en lecture seule, aucune dépendance à PYTHONHASHSEED.
Termine par `pytest -q`, puis `python scripts/01_count_ngrams.py --n 3 5 7`, et affiche summary.csv et legacy_comparison.md.
~~~

**Critère de fin.** Tests verts, 5/7-grammes identiques à `run.py`, écart des 3-grammes conforme.
**Sortie à me renvoyer.** `summary.csv` et `legacy_comparison.md`.

### Étape 2 — Top 30 %, jeux train/test et garde-fou (PDF tâches 5 et 6)
**But.** Le jeu d'entraînement que `run.py` ne produit pas, et un test chargé uniquement par la porte gardée.

~~~text
Étape 2. Relis PLAN_CODE.md sections 3 (D2 à D4, D10) et 4.

1. src/hids/ngrams.py (suite) :
   - top_fraction(counter, frac) : floor(frac × nombre de n-grammes distincts), au moins 1, égalités départagées par ordre lexicographique numérique.
   - select_features(class_counters, frac, order) : union ordonnée classe par classe (attaques par ordre alphabétique puis Normal), dédoublonnée par n-gramme (premier rang conservé).
2. src/hids/features.py : build_matrix(paths, features, n) : une ligne par TRACE, une colonne par feature = fréquence du n-gramme dans la trace. Matrice creuse CSR.
3. scripts/02_build_datasets.py --n 3 5 7 [--grouping category|pooled] : écrit dans outputs/datasets/ : features_n{n}.tsv (colonne F{j}, n-gramme, classe d'origine, fréquence train), train_n{n}.npz et test_n{n}.npz, train_meta.csv et test_meta.csv (trace_id, classe, dossier, split, label_binaire). Les features viennent du TRAIN uniquement ; le test réutilise les mêmes colonnes. Affiche pour chaque n : nombre de features, densité, taille mémoire.
4. src/hids/seal.py : load_test(n, purpose) est la SEULE porte de lecture de test_n{n}.npz et test_meta.csv. Purposes autorisés pour l'instant : "assignment" et "exploratory" ; "final" lève une erreur tant que docs/prereg.lock.json n'existe pas. Chaque appel ajoute une ligne à outputs/seal_log.jsonl (horodatage, purpose, n, hash du fichier).
5. tests : (a) exemple de l'énoncé : avec les dictionnaires Adduser, Hydra-FTP et Normal donnés dans le PDF, le top 30 % de chacun est [('5','195','5'),('191','5','133'),('240','102','221')], [('6','63','6'),('3','142','7'),('3','91','5')] et [('3','102','7'),('5','197','45'),('3','195','195')], il y a 9 features, et les deux lignes d'exemple valent 12,9,7,0,2,0,0,1,0 (Adduser) et 2,0,0,0,3,0,17,15,14 (Normal) ; (b) un n-gramme présent dans deux classes n'apparaît qu'une fois ; (c) deux exécutions avec PYTHONHASHSEED différents (subprocess) produisent le même features_n3.tsv (comparer les SHA-256) ; (d) aucune trace de test dans le train, mêmes colonnes des deux côtés.

Termine par `pytest -q` et `python scripts/02_build_datasets.py --n 3 5 7`.
~~~

**Critère de fin.** Tests verts, trois jeux construits, nombre de features affiché.
**Sortie à me renvoyer.** Le tableau « n, features, densité, mémoire ».

### Étape 3 — Classifieurs du devoir et évaluation
**But.** Terminer le volet A : classifieurs entraînés puis validés sur le test.

~~~text
Étape 3. Relis PLAN_CODE.md sections 3 (D10) et 4.

1. src/hids/evaluate.py : accuracy, matrice de confusion, taux de détection DR = TP/(TP+FN) et taux de fausses alarmes FPR = FP/(FP+TN) (attaque = positif), intervalles exacts de Clopper-Pearson.
2. scripts/03_assignment_classifiers.py --n 3 5 7 : modèles LinearSVC, LogisticRegression, MultinomialNB, DecisionTree, RandomForest (max_features="sqrt", n_estimators=200). Hyperparamètres choisis par GroupKFold(5) sur le TRAIN seulement (groupes : dossier d'attaque, ou trace pour le Normal), class_weight="balanced" quand disponible. Entraînement final sur tout le train, puis UNE évaluation sur le test via seal.load_test(n, purpose="assignment").
3. Sorties : outputs/results/assignment_n{n}.csv (modèle, accuracy, DR, FPR avec IC), matrices de confusion en png, et docs/assignment_report.md (tables pour n=3,5,7 et limites : test très déséquilibré, 4372 normales contre 241 attaques).

Interdit : choisir un hyperparamètre, un modèle ou un n d'après le test.
~~~

**Critère de fin.** `assignment_report.md` généré, test consulté une seule fois par configuration (vérifiable dans `seal_log.jsonl`).
**Sortie à me renvoyer.** Le tableau de résultats pour n = 3, 5, 7.

### Étape 4 — Simulateur de comptes et moments (points 2, 8, 17)
**But.** Pouvoir tester la théorie sans données réelles.

~~~text
Étape 4. Relis PLAN_CODE.md sections 3 (D5, D6) et 4.

1. src/hids/simulate.py : `sample(law, params, n, rng)` renvoie X (n×d) pour law dans : gaussian, poisson, negbin (NB2 : variance = λ + λ²/r), dirichlet_multinomial (longueur T variable), zinb (probabilité de zéro structurel π0). `true_moments(law, params)` renvoie μ et Σ théoriques. `make_two_class(law, d, effect_size, rng)` fabrique deux classes ± de moyennes différentes.
2. src/hids/moments.py : class_moments(X, y) (μ_y, Σ_y avec ddof=1), regularize(Σ, method, c) avec method dans {ridge : Σ + c·tr(Σ)/d·I, ledoit_wolf}, report(Σ) (rang, valeur propre min et max, conditionnement), cholesky_factor(Σ_reg).
3. tests : les moments empiriques convergent vers les théoriques (2×10⁵ tirages, tolérance justifiée) ; variance NB2 = λ + λ²/r ; variance Dirichlet-multinomiale = T π (1−π)(T+α0)/(1+α0) ; à T fixé, la covariance multinomiale a un rang d'au plus d−1 ; la régularisation ridge ramène le conditionnement sous un seuil.

Aucune donnée ADFA-LD dans cette étape.
~~~

**Critère de fin.** Tests verts. **Sortie à me renvoyer.** Aucune (juste `pytest -q` vert).

### Étape 5 — Les classifieurs à contrainte de chance (points 3, 4, 6, 18)
**But.** Le cœur de la recherche : quatre classifieurs, un dual de vérification, des tests de preuve.

~~~text
Étape 5. Relis PLAN_CODE.md sections 3 (D6, D8) et 4. Utilise cvxpy avec le solveur Clarabel.

Notation : y dans {+1 attaque, −1 normal}, Z = y(wᵀX+b). κ_gauss(p) = Φ⁻¹(p) et κ_cantelli(p) = sqrt(p/(1−p)), avec p dans [0,5 ; 1[ (lever une erreur sinon, car le problème n'est convexe que si p ≥ 1/2). ‖Σ^{1/2}w‖ = ‖Lᵀw‖ où L est le facteur de Cholesky de Σ régularisée.

Modes à implémenter dans src/hids/models.py, avec l'API fit(X, y, ...), decision_function, predict, margin_satisfaction(X, y) :
- "svc" : SVM linéaire classique (hinge) : min ½‖w‖² + C Σ ξ_i sous y_i(wᵀx_i+b) ≥ 1−ξ_i.
- "class" : min ½‖w‖² + C(ξ₊+ξ₋) sous, pour chaque classe y : y(wᵀμ_y+b) ≥ 1 − ξ_y + κ‖L_yᵀw‖, ξ_y ≥ 0. μ_y et Σ_y sont estimés dans fit() sur les données reçues.
- "point" : pour chaque trace i : y_i(wᵀx_i+b) ≥ 1 − ξ_i + κ‖L_{y_i}ᵀw‖, avec Σ_{y_i} de sa classe.
- "hybrid" : contraintes hinge déterministes par point PLUS le bloc "class".
- "ls" (LS-PSVC, DÉFINITION PROVISOIRE, à remplacer par celle du cours) : min ½‖w‖² + (γ/2) Σ_i [ (1−y_i(wᵀx_i+b))² + wᵀΣ_{y_i}w ]. Forme fermée en annulant le gradient en (w,b) (système linéaire de taille d+1) ; vérifier contre scipy.optimize.minimize. Documenter dans la docstring que cette définition est provisoire.
Le paramètre kappa_rule dans {"gaussian","cantelli"} s'applique aux modes class, point, hybrid.

Vérification (dual, pour les tests seulement), mode "point" :
  max_{α,z}  Σα_i − ½‖Σ_i(α_i y_i x_i − κ L_{y_i} z_i)‖²   sous  Σ_i α_i y_i = 0, 0 ≤ α_i ≤ C, ‖z_i‖ ≤ α_i ;  w = Σ_i(α_i y_i x_i − κ L_{y_i} z_i).
  KKT : α_i[y_i(wᵀx_i+b) −1 + ξ_i − κ‖L_{y_i}ᵀw‖] = 0 ; (C−α_i)ξ_i = 0 ; si α_i>0 : z_i = α_i L_{y_i}ᵀw/‖L_{y_i}ᵀw‖ (à l'alignement près).

Tests (tests/test_models.py) :
(a) κ=0 (mode "point") coïncide avec sklearn SVC(kernel="linear", C) sur les mêmes données (w, b, objectif, tolérance 1e-4).
(b) Écart primal-dual < 1e-6 en valeur relative et complémentarité KKT < 1e-6 sur une instance aléatoire de 12 points en dimension 3 avec κ=1,5 et C=2 (ordre de grandeur observé dans mes essais : écart de 1e-8).
(c) Proposition 1 : pour X gaussien, avec b ajusté pour que la contrainte gaussienne soit tendue, la fréquence mesurée sur 2×10⁶ tirages vaut p à la tolérance Monte Carlo près pour p dans {0,8 ; 0,9 ; 0,95} (valeurs obtenues dans mes essais : 0,8001 ; 0,8996 ; 0,9500). Avec κ_cantelli la fréquence est supérieure ou égale à p.
(d) Contre-exemple : loi à deux points de moyenne 0 et variance 1 (valeurs −t avec probabilité 1/(1+t²), 1/t sinon, t = Φ⁻¹(0,9)), seuil juste au-dessus de −t : fréquence 0,6216 au lieu de 0,9 (calcul exact).
(e) p < 0,5 lève une erreur.

Ne tune rien sur des données réelles dans cette étape.
~~~

**Critère de fin.** Les tests (a) à (e) passent, sans aucun assouplissement.
**Sortie à me renvoyer.** La sortie de `pytest tests/test_models.py -v`.

### Étape 6 — Monte Carlo séparé (points 8, 10, 18)
**But.** Savoir, sur des lois connues, quand la contrainte gaussienne tient et quand elle casse.

~~~text
Étape 6. Relis PLAN_CODE.md sections 3 (D6, D7) et 4.

src/hids/montecarlo.py + scripts/06_montecarlo.py :
- Grille : loi dans {gaussian, poisson, negbin(r=2,5,20), dirichlet_multinomial, zinb} × d dans {5,20} × p dans {0,8 ; 0,9 ; 0,95} × modèle dans {svc, class+gaussian, class+cantelli, ls} × effectif d'entraînement par classe N dans {200, 833} × 30 répétitions (seeds distinctes).
- Pour chaque répétition : tirer un train, estimer μ_y et Σ_y sur ce train SEULEMENT, apprendre le modèle, puis tirer un jeu frais de M = 10⁴ points par classe (autre seed) et mesurer S_y = fraction de points tels que y(wᵀx+b) ≥ 1 − ξ_y (ξ_y appris), plus FPR et rappel.
- Sorties : outputs/montecarlo/table.csv (loi, d, N, p, modèle, moyenne de S sur les répétitions, IC 95 %) et figure S contre p avec la diagonale.
- Attendus à confirmer ou infirmer (écrire le verdict dans docs/LOG.md, y compris si c'est défavorable) : gaussien proche de p (légèrement sous p à cause de l'erreur d'estimation de μ et Σ) ; Cantelli au moins égal à p partout ; gaussien en défaut sur NB avec r faible et sur Dirichlet-multinomiale.
- Optionnel : une règle Chernoff pour comptes de Poisson indépendants (borne exp(θ s0 + Σ λ_k (e^{−θ y w_k} − 1)) avec balayage de θ), comparée aux deux autres règles.
~~~

**Critère de fin.** `table.csv` et la figure existent, verdict écrit dans `docs/LOG.md`.
**Sortie à me renvoyer.** `table.csv` (ou ses premières lignes) et la figure.

### Étape 7 — Représentation de recherche et moments réels (points 2, 5, 8) — *prompt provisoire*

~~~text
Étape 7. Relis PLAN_CODE.md sections 3 (D5, D6) et 4. Entrées : les jeux de l'étape 2, côté TRAIN uniquement. N'ouvre pas le test.

1. src/hids/features.py : reduce_features(X_train, y_binary, K, seed) : sélection de K colonnes par information mutuelle (mutual_info_classif, discrete_features=True) sur le train, avec une baseline de permutation (20 permutations des étiquettes) : ne garder que les colonnes dont l'information mutuelle dépasse le quantile 95 % permuté. Transformations : raw, sqrt, log1p, relative (division par la longueur de la trace, longueur conservée en colonne optionnelle). Sauvegarder les indices de colonnes retenues.
2. scripts/07_representation.py : pour la représentation « unigramme » (compte des 150 appels distincts du train, d = 150, sans sélection), puis pour n dans {3,5,7}, K dans {20,50,100,200}, transformation dans {raw, sqrt, log1p} (la classe Attack n'a que 505 traces d'entraînement, donc un rang d'au plus 504) : écrire outputs/representation/summary.csv avec (n, K, transformation, effectif par classe, rang de Σ_y, ratio effectif/K, conditionnement avant et après régularisation ridge c dans {0,01 ; 0,1 ; 1}) et la figure des spectres.
3. Tests : μ et Σ n'utilisent que des lignes train (assertion sur trace_id) ; la sélection de colonnes ne change pas si on permute l'ordre des lignes.

Aucune métrique de test. Résultat attendu : un choix argumenté de (n, K, transformation, c), à figer à l'étape 11.
~~~

**Sortie à me renvoyer.** `summary.csv` et la figure.

### Étape 8 — Modèles de comptage (point 17) — *prompt provisoire*

~~~text
Étape 8. Données : traces d'entraînement uniquement ; la validation croisée groupée sert de contrôle d'ajustement hors échantillon.

src/hids/counts_tests.py + scripts/08_counting_models.py :
- Compter les appels (unigrammes) par fenêtre (W=76, pas 10) et par trace. Pour les 30 appels les plus fréquents et 30 appels rares (fréquence train inférieure à un seuil documenté) : ajuster Poisson (décalage log T), binomiale négative NB2 (statsmodels GLM, alpha estimé) et ZINB.
- Tests : surdispersion de Cameron-Trivedi, rapport de vraisemblance Poisson contre NB avec loi nulle ½χ²₀+½χ²₁ (diviser par 2 la p-valeur du χ²₁), χ² de Pearson avec regroupement des classes rares, fraction de zéros observée contre prédite, AIC.
- Longueur des séquences : distribution de T (log-normale, binomiale négative) et dispersion en fonction de T.
- Sorties : outputs/counts/per_call.csv, figures (rootogramme suspendu, dispersion contre moyenne), et un verdict écrit dans docs/LOG.md.
~~~

**Sortie à me renvoyer.** `per_call.csv` (résumé) et le verdict.

### Étape 9 — Normalité des scores, Mahalanobis, ellipse (points 5, 7) — *prompt provisoire*

~~~text
Étape 9. Données : TRAIN seulement. Les scores sont des scores HORS ÉCHANTILLON (validation croisée groupée) : chaque trace est notée par un modèle qui ne l'a pas vue.

src/hids/diagnostics.py + scripts/09_score_diagnostics.py :
- Scores Z = y(wᵀx+b) hors échantillon pour les modèles svc et class+cantelli, par classe : QQ-plot, test d'Anderson-Darling et distance de Kolmogorov-Smirnov au gaussien ajusté, asymétrie et kurtosis, y compris dans la queue (quantiles 1 %, 5 %).
- Marge de Mahalanobis M = y(wᵀμ+b)/‖Σ^{1/2}w‖ par classe.
- Table ellipse contre chance margin : pour d dans {2,10,50,K} et p dans {0,8 ; 0,9 ; 0,95}, κ gaussien, κ Cantelli, rayon de couverture gaussien sqrt(χ²_{d,p}), rayon de Tchebychev sqrt(d/(1−p)), couverture de l'ellipse de rayon κ (CDF du χ²_d en κ²).
- Fonctions evaluate.py : hoeffding_eps(n, δ) et borne de Rademacher pour classe linéaire ‖w‖ ≤ B, ‖x‖ ≤ R.
~~~

### Étape 10 — Métriques discrètes et divergences (points 12, 13) — *prompt provisoire*

~~~text
Étape 10. Rappel : d'après l'énoncé, ADFA-LD vient d'un seul serveur. Vérifie dans audit.md (étape 0) qu'aucun identifiant de programme ou d'hôte n'apparaît dans les noms de fichiers. S'il n'y en a pas, l'analyse « par programme ou hôte » est impossible ici (elle est prévue sur LID-DS, étape 15) : travailler par trace.

src/hids/metrics_discrete.py + scripts/10_discrete_metrics.py (TRAIN uniquement) :
- Overlap (1 si différent, 0 sinon) et VDM avec P(label | appel) estimé sur le train avec lissage de Laplace α (documenter α), q=1 et q=2.
- Poids par information mutuelle I(appel ; classe), avec baseline de permutation.
- Distance d'édition entre fenêtres (rapidfuzz), coût de substitution = distance VDM entre appels.
- Divergences entre distributions d'appels de deux traces (fréquences lissées, α documenté) : Jensen-Shannon, Hellinger, KL lissée. Noyaux exp(−γ d) : tester la positivité (spectre de la matrice de Gram sur 500 traces tirées) pour JS, Hellinger (attendus valides) et KL, édition (non garantis).
- Bruit contre action malveillante : loi nulle de JS entre paires de traces NORMALES, et bootstrap multinomial à longueur T fixée ; quantile 1−a ; puis taux d'attaques au-dessus du quantile, calculé sur les traces d'attaque du train.
~~~

### Étape 11 — Pré-enregistrement et scellement (point 15) — *prompt provisoire*

~~~text
Étape 11. Aucune évaluation de test dans cette étape.

1. docs/prereg.md : rédige (à partir de la section 9 du dossier de recherche et de PLAN_CODE.md D5 à D9) le tableau H0/H1 : hypothèse, H0, H1, variable de réponse, effet minimal utile, test, critère d'abandon, plus : définition exacte de S(p) (D7), valeurs figées de (n, K, transformation, c, p, δ, Δ), correction de Holm, liste des baselines, règles pour les résultats nuls. Utilise EXACTEMENT les valeurs que j'aurai validées ; s'il en manque, arrête-toi et demande.
2. scripts/11_freeze.py : calcule le SHA-256 de prereg.md, config.yaml, des listes de trace_id train et test, des features_n{n}.tsv retenus, du hash git, et écrit docs/prereg.lock.json.
3. seal.py : le purpose "final" n'est autorisé que si docs/prereg.lock.json existe ET que les hashes courants correspondent. Toute modification de prereg.md après verrouillage doit passer par prereg_v2.md (le verrou v1 reste).
4. Tests : "final" refusé sans verrou, refusé si config.yaml a changé, accepté sinon ; chaque accès est journalisé.
~~~

### Étape 12 — Entraînement réel et baselines à budgets égaux (points 4, 16) — *prompt provisoire*

~~~text
Étape 12. Données : TRAIN seulement.

src/hids/baselines.py et scripts/12_train_real.py :
- Validation croisée imbriquée groupée (externe 5, interne 3) pour : svc, class+gaussian, class+cantelli, ls, hybrid ; grille de taille identique pour tous (C, p, c de régularisation), même temps de calcul maximal, même découpage. Journaliser le nombre de configurations et le temps écoulé.
- Baselines : SVC déterministe et RandomForest sur les mêmes K features ; STIDE (fenêtres glissantes de longueur 6, taux de non-appariement avec les séquences normales du train, seuil choisi par validation croisée) ; optionnel : fenêtres de 76 appels (pas 10) + forêt aléatoire, comme dans la référence Aghaei et Serpen. Attention : dans cet article la définition du taux de détection est écrite TN/(TN+FP), qui est incohérente ; utiliser DR = TP/(TP+FN).
- Gel : sauvegarder chaque modèle final dans outputs/models/ avec ses hyperparamètres et un SHA-256. Résultats hors échantillon (validation croisée) dans outputs/results/oof_summary.csv.
- Leave-one-family-out sur les dossiers d'ENTRAÎNEMENT des 6 familles (entraîner sur 5 familles, évaluer hors échantillon sur la 6e), résultats dans le même dossier.
~~~

### Étape 13 — Expérience décisive (points 7, 8, 10, 19) — *prompt provisoire, SCELLÉE*

~~~text
Étape 13. Cette étape ouvre le test UNE seule fois, via seal.load_test(n, purpose="final") (le verrou de l'étape 11 doit exister). Ne ré-entraîne rien : charge les modèles gelés de l'étape 12 et vérifie leurs SHA-256.

scripts/13_final_eval.py :
- Par modèle et par classe : S(p) selon la définition figée dans prereg.md. Normal (4372 traces) : IC exact par trace. Attack regroupé (241 traces, 18 dossiers) : donner DEUX IC étiquetés, l'IC par bootstrap par grappes (grappe = dossier, 2000 rééchantillonnages, approximatif avec 18 grappes) et l'IC exact par trace (optimiste). Par famille (3 dossiers chacune) : effectifs et fréquences descriptifs, IC par trace marqué « optimiste », aucun bootstrap par grappes. FPR et rappel avec Clopper-Pearson. Rappel à FPR = 1 %, par famille, à titre descriptif.
- Appels rares : stratifier les traces selon la présence d'appels dont la fréquence train est inférieure au seuil figé, et comparer S(p) entre strates.
- Tests des hypothèses de prereg.md avec correction de Holm. Pour chaque hypothèse : rejetée, non rejetée, ou critère d'abandon atteint.
- Bornes : Hoeffding et Rademacher (evaluate.py) comparées aux fréquences observées.
- Écrire docs/results_final.md : toutes les lignes, favorables ou non, sans retrait. Figures : S(p) contre p avec diagonale, rappel à FPR 1 %, distribution des marges.
~~~

**Sortie à me renvoyer.** `results_final.md`.

### Étape 14 — Extensions (point 9) — *prompt provisoire, EXPLORATOIRE*

~~~text
Étape 14. Tout résultat ici est étiqueté "exploratoire" ; les accès au test utilisent purpose="exploratory" et ne modifient pas les conclusions de l'étape 13.

src/hids/extensions.py :
- Incertitude de sortie : pour chaque trace, (μ_x, Σ_x) estimés sur ses fenêtres (K ≤ 20) ; décision attaque si (wᵀμ_x+b)/sqrt(wᵀΣ_x w) ≥ κ_cantelli, normal si ≤ −κ_cantelli, sinon "à examiner". Courbe risque-couverture.
- Insertion d'appels (mimicry) : budget k dans {1 %, 5 %, 10 %} de la longueur ; (i) entraînement robuste avec la contrainte  wᵀμ + b − k·ρ(w) ≥ 1−ξ+κ‖Σ^{1/2}w‖ où ρ(w) = max(0, −min_j w_j) (comptes bruts ou log uniquement) ; (ii) attaque simulée : insérer, à des positions aléatoires, des extraits de traces normales du train, recalculer les features, mesurer la chute du rappel.
- Balayage de la régularisation de Σ (c en grille logarithmique de 0 à 1) en validation croisée du train : conditionnement, S(p), rappel à FPR 1 %, stabilité de w entre plis (angle).
~~~

### Étape 15 — Validité externe LID-DS (point 20) — *prompt provisoire, CONDITIONNELLE*

~~~text
Étape 15. À faire seulement si LID-DS est téléchargé en local (dites-le moi avant). Ne devine pas le format : inspecte d'abord un enregistrement réel, puis écris src/hids/lid_ds.py.

- Correspondance des événements : établir la table numéro d'appel ADFA-LD vers nom d'appel (noyau et architecture de chaque collecte à documenter), la vérifier sur des exemples, mesurer la fraction d'appels non appariés. Règle d'étiquetage figée avant évaluation : une fenêtre est "attaque" si elle recouvre une étape d'attaque annotée. Unité indépendante : l'enregistrement.
- Protocole : (1) entraîner sur ADFA-LD et tester sur LID-DS sans ré-entraîner ; (2) entraîner et tester dans LID-DS (découpage par enregistrement et scénario). Rapporter S(p), rappel à FPR 1 % avec IC.
- Écart de génération : JS entre distributions agrégées d'appels, Kolmogorov-Smirnov sur les longueurs, fraction d'alphabet commun. Si la conclusion de l'étape 13 change de sens, l'écrire comme dépendante du jeu.
~~~

### Étape 16 — Rapport, traçabilité, reproduction (points 11, 16) — *prompt provisoire*

~~~text
Étape 16.

1. src/hids/report.py : assemble tables (CSV + Markdown) et figures de toutes les étapes dans outputs/report/.
2. traceability.json : version de Python, versions des paquets, hash git, seeds, SHA-256 des listes de fichiers de données, du config.yaml, de prereg.md et des modèles gelés, licences et provenance d'ADFA-LD (et de LID-DS si utilisé).
3. Makefile ou run_all.ps1 / run_all.sh : `reproduce` enchaîne les étapes 0 à 16 ; l'étape 13 n'est lancée qu'avec `--final`.
4. README.md : comment reproduire, ce qui est scellé, où sont les résultats défavorables.
5. Contrôle : dans un environnement vierge (nouveau venv + clone), lancer les tests et le pipeline sur une mini-arborescence synthétique (tests/data_mini/).
~~~

---

## 7. Suivi

- [x] 0 Socle et audit  - [ ] 1 N-grammes  - [ ] 2 Jeux et garde-fou  - [ ] 3 Classifieurs du devoir
- [ ] 4 Simulateur  - [ ] 5 Classifieurs de chance  - [ ] 6 Monte Carlo
- [ ] 7 Représentation  - [ ] 8 Comptage  - [ ] 9 Diagnostics  - [ ] 10 Métriques discrètes
- [ ] 11 Pré-enregistrement  - [ ] 12 Entraînement réel  - [ ] 13 Expérience décisive
- [ ] 14 Extensions  - [ ] 15 LID-DS  - [ ] 16 Rapport

**À me fournir pour débloquer la suite :** définition du LS-PSVC de votre cours (étape 5), validation des seuils D9 (étape 11), accès à LID-DS ou non (étape 15), échéance du travail.