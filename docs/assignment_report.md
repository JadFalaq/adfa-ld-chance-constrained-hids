# Volet A : classifieurs du devoir

Fichier généré par `scripts/03_assignment_classifiers.py`.

Hyperparamètres fixés a priori. Le test n'a servi ni à choisir n ni à choisir un modèle : ces tables ne désignent pas de meilleur modèle.

## n = 3

| Modèle | CV bal-acc lex | CV bal-acc support | Test accuracy | Test bal-acc | DR [IC 95 %] | FPR [IC 95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| LinearSVC | 0.5593 | 0.5568 | 0.7711 | 0.5652 | 0.9544 [0.9198, 0.9770] | 0.2180 [0.2058, 0.2305] |
| LogisticRegression | 0.6410 | 0.6412 | 0.8077 | 0.6172 | 0.9544 [0.9198, 0.9770] | 0.1821 [0.1707, 0.1938] |
| MultinomialNB | 0.4685 | 0.4659 | 0.8112 | 0.4621 | 0.8216 [0.7673, 0.8678] | 0.1661 [0.1551, 0.1774] |
| DecisionTree | 0.5334 | 0.5615 | 0.5977 | 0.4672 | 0.8548 [0.8039, 0.8967] | 0.3957 [0.3812, 0.4104] |
| RandomForest | 0.6732 | 0.6671 | 0.8918 | 0.6599 | 0.8880 [0.8412, 0.9249] | 0.0956 [0.0871, 0.1047] |

## n = 5

| Modèle | CV bal-acc lex | CV bal-acc support | Test accuracy | Test bal-acc | DR [IC 95 %] | FPR [IC 95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| LinearSVC | 0.6274 | 0.6304 | 0.8212 | 0.6344 | 0.9295 [0.8895, 0.9584] | 0.1683 [0.1574, 0.1798] |
| LogisticRegression | 0.6388 | 0.6432 | 0.8266 | 0.6671 | 0.9419 [0.9045, 0.9679] | 0.1649 [0.1540, 0.1763] |
| MultinomialNB | 0.5458 | 0.5462 | 0.8064 | 0.5211 | 0.8880 [0.8412, 0.9249] | 0.1768 [0.1656, 0.1884] |
| DecisionTree | 0.4897 | 0.4987 | 0.8563 | 0.5395 | 0.8050 [0.7492, 0.8530] | 0.1251 [0.1154, 0.1353] |
| RandomForest | 0.6290 | 0.6054 | 0.8953 | 0.5904 | 0.8091 [0.7537, 0.8567] | 0.0874 [0.0792, 0.0961] |

## n = 7

| Modèle | CV bal-acc lex | CV bal-acc support | Test accuracy | Test bal-acc | DR [IC 95 %] | FPR [IC 95 %] |
| --- | --- | --- | --- | --- | --- | --- |
| LinearSVC | 0.5934 | 0.5934 | 0.7910 | 0.6002 | 0.9751 [0.9466, 0.9908] | 0.1990 [0.1872, 0.2111] |
| LogisticRegression | 0.6074 | 0.6076 | 0.8034 | 0.6067 | 0.9668 [0.9356, 0.9856] | 0.1860 [0.1745, 0.1978] |
| MultinomialNB | 0.5528 | 0.5528 | 0.8313 | 0.5132 | 0.8506 [0.7992, 0.8931] | 0.1507 [0.1402, 0.1617] |
| DecisionTree | 0.4944 | 0.5070 | 0.7847 | 0.4925 | 0.9378 [0.8994, 0.9647] | 0.1990 [0.1872, 0.2111] |
| RandomForest | 0.5662 | 0.5634 | 0.7156 | 0.5486 | 0.9917 [0.9703, 0.9990] | 0.2756 [0.2624, 0.2891] |

## Limites

- Test très déséquilibré : 4372 normales contre 241 attaques. « Toujours Normal » atteint déjà 94,78 % d'accuracy.
- Les IC de Clopper-Pearson traitent chaque trace comme indépendante. Les 241 attaques viennent de 18 dossiers : l'IC du DR est donc probablement trop étroit.
- Le rappel par famille est descriptif (20 à 59 traces, 3 dossiers par famille).
- Les features sont sélectionnées sur tout le train, avant le découpage de la CV : les scores de CV peuvent être optimistes.

## IC par grappes

Bootstrap percentile à 95 % du DR : les 18 dossiers d'attaque du test sont rééchantillonnés avec remise, 3 par famille, B = 2000, seed 42.
Avec 3 dossiers par famille, le nombre de tirages distincts est limité et l'IC par grappes peut lui-même être trop étroit : c'est un ordre de grandeur.

Le FPR garde Clopper-Pearson, sous l'hypothèse de traces Normal indépendantes (ADFA-LD n'a pas d'identifiant de session).

| n | Modèle | DR | IC Clopper-Pearson | IC grappes | Largeur grappes / CP | FPR [IC Clopper-Pearson] |
| --- | --- | --- | --- | --- | --- | --- |
| 3 | LinearSVC | 0.9544 | [0.9198, 0.9770] | [0.9044, 0.9919] | 1.53 | 0.2180 [0.2058, 0.2305] |
| 3 | LogisticRegression | 0.9544 | [0.9198, 0.9770] | [0.9044, 0.9919] | 1.53 | 0.1821 [0.1707, 0.1938] |
| 3 | MultinomialNB | 0.8216 | [0.7673, 0.8678] | [0.7889, 0.8643] | 0.75 | 0.1661 [0.1551, 0.1774] |
| 3 | DecisionTree | 0.8548 | [0.8039, 0.8967] | [0.7876, 0.9175] | 1.40 | 0.3957 [0.3812, 0.4104] |
| 3 | RandomForest | 0.8880 | [0.8412, 0.9249] | [0.8235, 0.9545] | 1.57 | 0.0956 [0.0871, 0.1047] |
| 5 | LinearSVC | 0.9295 | [0.8895, 0.9584] | [0.8768, 0.9739] | 1.41 | 0.1683 [0.1574, 0.1798] |
| 5 | LogisticRegression | 0.9419 | [0.9045, 0.9679] | [0.9016, 0.9779] | 1.20 | 0.1649 [0.1540, 0.1763] |
| 5 | MultinomialNB | 0.8880 | [0.8412, 0.9249] | [0.8608, 0.9145] | 0.64 | 0.1768 [0.1656, 0.1884] |
| 5 | DecisionTree | 0.8050 | [0.7492, 0.8530] | [0.7416, 0.8675] | 1.21 | 0.1251 [0.1154, 0.1353] |
| 5 | RandomForest | 0.8091 | [0.7537, 0.8567] | [0.7291, 0.8869] | 1.53 | 0.0874 [0.0792, 0.0961] |
| 7 | LinearSVC | 0.9751 | [0.9466, 0.9908] | [0.9498, 0.9955] | 1.03 | 0.1990 [0.1872, 0.2111] |
| 7 | LogisticRegression | 0.9668 | [0.9356, 0.9856] | [0.9431, 0.9901] | 0.94 | 0.1860 [0.1745, 0.1978] |
| 7 | MultinomialNB | 0.8506 | [0.7992, 0.8931] | [0.8029, 0.8970] | 1.00 | 0.1507 [0.1402, 0.1617] |
| 7 | DecisionTree | 0.9378 | [0.8994, 0.9647] | [0.9151, 0.9636] | 0.74 | 0.1990 [0.1872, 0.2111] |
| 7 | RandomForest | 0.9917 | [0.9703, 0.9990] | [0.9844, 1.0000] | 0.54 | 0.2756 [0.2624, 0.2891] |

## Analyse de sensibilité (CV, train seulement)

Validation croisée sur le train seulement, `StratifiedGroupKFold(5)` : le test n'est pas consulté. Valeurs : moyenne ± écart-type par pli.

Biais connu : les features ont été sélectionnées sur tout le train avant le découpage, ce qui rend ces scores optimistes (corrigé à l'étape 7).

DR@FPR : seuil lu sur le pli de validation lui-même, donc description de la courbe ROC et non performance à seuil fixé. Avec environ 167 normales par pli, FPR = 1 % correspond à une ou deux fausses alarmes.

Contrôle : la configuration de l'étape 3 reproduit `results_cv.csv` (écart maximal de balanced accuracy : 1.11e-16).

| n | Modèle | class_weight | Échelle | max_iter | Bal-acc | DR | FPR | AUC | DR@FPR5 % | DR@FPR1 % | ConvergenceWarning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | LinearSVC | balanced | raw | defaut_etape3 | 0.559 ± 0.061 | 0.972 ± 0.012 | 0.084 ± 0.029 | 0.958 ± 0.021 | 0.743 ± 0.216 | 0.184 ± 0.183 | 5/5 |
| 3 | LinearSVC | balanced | l1 | defaut_etape3 | 0.511 ± 0.016 | 0.785 ± 0.022 | 0.052 ± 0.021 | 0.953 ± 0.013 | 0.765 ± 0.101 | 0.374 ± 0.161 | 0/5 |
| 3 | LinearSVC | None | raw | defaut_etape3 | 0.572 ± 0.040 | 0.970 ± 0.012 | 0.078 ± 0.026 | 0.958 ± 0.017 | 0.782 ± 0.187 | 0.184 ± 0.115 | 5/5 |
| 3 | LinearSVC | None | l1 | defaut_etape3 | 0.325 ± 0.021 | 0.457 ± 0.038 | 0.007 ± 0.006 | 0.953 ± 0.011 | 0.795 ± 0.067 | 0.524 ± 0.201 | 0/5 |
| 3 | LinearSVC | balanced | raw | 100000 | 0.537 ± 0.053 | 0.964 ± 0.009 | 0.091 ± 0.034 | 0.949 ± 0.026 | 0.622 ± 0.293 | 0.129 ± 0.186 | 5/5 |
| 3 | LogisticRegression | balanced | raw | defaut_etape3 | 0.641 ± 0.043 | 0.968 ± 0.009 | 0.060 ± 0.019 | 0.975 ± 0.010 | 0.928 ± 0.060 | 0.441 ± 0.277 | 4/5 |
| 3 | LogisticRegression | balanced | l1 | defaut_etape3 | 0.451 ± 0.023 | 0.824 ± 0.015 | 0.144 ± 0.039 | 0.913 ± 0.019 | 0.585 ± 0.130 | 0.307 ± 0.157 | 0/5 |
| 3 | LogisticRegression | None | raw | defaut_etape3 | 0.636 ± 0.051 | 0.962 ± 0.012 | 0.043 ± 0.020 | 0.978 ± 0.010 | 0.948 ± 0.034 | 0.526 ± 0.280 | 1/5 |
| 3 | LogisticRegression | None | l1 | defaut_etape3 | 0.164 ± 0.013 | 0.088 ± 0.014 | 0.004 ± 0.005 | 0.907 ± 0.010 | 0.697 ± 0.057 | 0.360 ± 0.140 | 0/5 |
| 3 | LogisticRegression | balanced | raw | 20000 | 0.639 ± 0.045 | 0.968 ± 0.009 | 0.060 ± 0.019 | 0.975 ± 0.010 | 0.928 ± 0.060 | 0.433 ± 0.280 | 0/5 |
| 3 | RandomForest | balanced | raw | defaut_etape3 | 0.673 ± 0.067 | 0.946 ± 0.027 | 0.041 ± 0.019 | 0.986 ± 0.009 | 0.944 ± 0.033 | 0.796 ± 0.159 | 0/5 |
| 3 | RandomForest | balanced | l1 | defaut_etape3 | 0.676 ± 0.022 | 0.956 ± 0.022 | 0.031 ± 0.014 | 0.988 ± 0.008 | 0.974 ± 0.014 | 0.772 ± 0.202 | 0/5 |
| 3 | RandomForest | None | raw | defaut_etape3 | 0.618 ± 0.078 | 0.889 ± 0.040 | 0.001 ± 0.002 | 0.990 ± 0.006 | 0.964 ± 0.018 | 0.922 ± 0.041 | 0/5 |
| 3 | RandomForest | None | l1 | defaut_etape3 | 0.661 ± 0.029 | 0.917 ± 0.028 | 0.001 ± 0.002 | 0.992 ± 0.006 | 0.980 ± 0.015 | 0.943 ± 0.040 | 0/5 |
| 5 | LinearSVC | balanced | raw | defaut_etape3 | 0.627 ± 0.017 | 0.962 ± 0.016 | 0.047 ± 0.017 | 0.973 ± 0.009 | 0.933 ± 0.066 | 0.185 ± 0.173 | 5/5 |
| 5 | LinearSVC | balanced | l1 | defaut_etape3 | 0.503 ± 0.010 | 0.695 ± 0.016 | 0.040 ± 0.021 | 0.939 ± 0.017 | 0.711 ± 0.144 | 0.341 ± 0.185 | 0/5 |
| 5 | LinearSVC | None | raw | defaut_etape3 | 0.622 ± 0.019 | 0.960 ± 0.015 | 0.048 ± 0.015 | 0.974 ± 0.009 | 0.921 ± 0.090 | 0.203 ± 0.176 | 5/5 |
| 5 | LinearSVC | None | l1 | defaut_etape3 | 0.246 ± 0.011 | 0.213 ± 0.013 | 0.005 ± 0.007 | 0.940 ± 0.013 | 0.794 ± 0.094 | 0.506 ± 0.247 | 0/5 |
| 5 | LinearSVC | balanced | raw | 100000 | 0.632 ± 0.028 | 0.960 ± 0.015 | 0.038 ± 0.021 | 0.978 ± 0.012 | 0.950 ± 0.039 | 0.443 ± 0.343 | 2/5 |
| 5 | LogisticRegression | balanced | raw | defaut_etape3 | 0.639 ± 0.024 | 0.964 ± 0.016 | 0.047 ± 0.021 | 0.980 ± 0.011 | 0.964 ± 0.026 | 0.498 ± 0.266 | 0/5 |
| 5 | LogisticRegression | balanced | l1 | defaut_etape3 | 0.480 ± 0.030 | 0.927 ± 0.014 | 0.327 ± 0.058 | 0.897 ± 0.021 | 0.479 ± 0.150 | 0.181 ± 0.085 | 0/5 |
| 5 | LogisticRegression | None | raw | defaut_etape3 | 0.625 ± 0.017 | 0.933 ± 0.022 | 0.029 ± 0.014 | 0.981 ± 0.010 | 0.964 ± 0.021 | 0.572 ± 0.298 | 0/5 |
| 5 | LogisticRegression | None | l1 | defaut_etape3 | 0.143 ± 0.000 | 0.000 ± 0.000 | 0.002 ± 0.003 | 0.896 ± 0.012 | 0.722 ± 0.057 | 0.466 ± 0.229 | 0/5 |
| 5 | LogisticRegression | balanced | raw | 20000 | 0.639 ± 0.024 | 0.964 ± 0.016 | 0.047 ± 0.021 | 0.980 ± 0.011 | 0.964 ± 0.026 | 0.498 ± 0.266 | 0/5 |
| 5 | RandomForest | balanced | raw | defaut_etape3 | 0.629 ± 0.070 | 0.838 ± 0.021 | 0.036 ± 0.018 | 0.975 ± 0.012 | 0.907 ± 0.057 | 0.547 ± 0.245 | 0/5 |
| 5 | RandomForest | balanced | l1 | defaut_etape3 | 0.607 ± 0.029 | 0.865 ± 0.023 | 0.025 ± 0.010 | 0.980 ± 0.008 | 0.961 ± 0.008 | 0.562 ± 0.147 | 0/5 |
| 5 | RandomForest | None | raw | defaut_etape3 | 0.582 ± 0.053 | 0.786 ± 0.023 | 0.001 ± 0.002 | 0.983 ± 0.007 | 0.943 ± 0.016 | 0.838 ± 0.063 | 0/5 |
| 5 | RandomForest | None | l1 | defaut_etape3 | 0.566 ± 0.041 | 0.796 ± 0.028 | 0.005 ± 0.002 | 0.986 ± 0.008 | 0.962 ± 0.012 | 0.861 ± 0.073 | 0/5 |
| 7 | LinearSVC | balanced | raw | defaut_etape3 | 0.593 ± 0.022 | 0.960 ± 0.014 | 0.082 ± 0.016 | 0.971 ± 0.006 | 0.886 ± 0.057 | 0.295 ± 0.255 | 5/5 |
| 7 | LinearSVC | balanced | l1 | defaut_etape3 | 0.439 ± 0.014 | 0.577 ± 0.019 | 0.040 ± 0.022 | 0.930 ± 0.018 | 0.683 ± 0.164 | 0.278 ± 0.159 | 0/5 |
| 7 | LinearSVC | None | raw | defaut_etape3 | 0.603 ± 0.015 | 0.956 ± 0.015 | 0.076 ± 0.018 | 0.974 ± 0.008 | 0.914 ± 0.046 | 0.324 ± 0.264 | 5/5 |
| 7 | LinearSVC | None | l1 | defaut_etape3 | 0.207 ± 0.018 | 0.110 ± 0.022 | 0.005 ± 0.007 | 0.931 ± 0.013 | 0.794 ± 0.095 | 0.446 ± 0.242 | 0/5 |
| 7 | LinearSVC | balanced | raw | 100000 | 0.593 ± 0.016 | 0.958 ± 0.012 | 0.076 ± 0.022 | 0.976 ± 0.010 | 0.898 ± 0.062 | 0.469 ± 0.317 | 1/5 |
| 7 | LogisticRegression | balanced | raw | defaut_etape3 | 0.607 ± 0.021 | 0.960 ± 0.014 | 0.073 ± 0.021 | 0.978 ± 0.009 | 0.938 ± 0.033 | 0.503 ± 0.286 | 0/5 |
| 7 | LogisticRegression | balanced | l1 | defaut_etape3 | 0.434 ± 0.026 | 0.939 ± 0.014 | 0.475 ± 0.029 | 0.880 ± 0.029 | 0.399 ± 0.191 | 0.093 ± 0.054 | 0/5 |
| 7 | LogisticRegression | None | raw | defaut_etape3 | 0.602 ± 0.021 | 0.876 ± 0.034 | 0.023 ± 0.012 | 0.980 ± 0.009 | 0.951 ± 0.034 | 0.562 ± 0.314 | 0/5 |
| 7 | LogisticRegression | None | l1 | defaut_etape3 | 0.143 ± 0.000 | 0.000 ± 0.000 | 0.002 ± 0.003 | 0.894 ± 0.015 | 0.740 ± 0.067 | 0.557 ± 0.282 | 0/5 |
| 7 | LogisticRegression | balanced | raw | 20000 | 0.607 ± 0.021 | 0.960 ± 0.014 | 0.073 ± 0.021 | 0.978 ± 0.009 | 0.938 ± 0.033 | 0.503 ± 0.286 | 0/5 |
| 7 | RandomForest | balanced | raw | defaut_etape3 | 0.566 ± 0.035 | 0.986 ± 0.014 | 0.199 ± 0.051 | 0.932 ± 0.024 | 0.452 ± 0.132 | 0.193 ± 0.099 | 0/5 |
| 7 | RandomForest | balanced | l1 | defaut_etape3 | 0.556 ± 0.034 | 0.992 ± 0.012 | 0.199 ± 0.048 | 0.931 ± 0.023 | 0.461 ± 0.146 | 0.193 ± 0.093 | 0/5 |
| 7 | RandomForest | None | raw | defaut_etape3 | 0.515 ± 0.041 | 0.952 ± 0.020 | 0.078 ± 0.035 | 0.969 ± 0.014 | 0.827 ± 0.223 | 0.344 ± 0.168 | 0/5 |
| 7 | RandomForest | None | l1 | defaut_etape3 | 0.519 ± 0.011 | 0.950 ± 0.027 | 0.080 ± 0.036 | 0.967 ± 0.015 | 0.817 ± 0.216 | 0.314 ± 0.173 | 0/5 |

## Diagnostic des normales (train seulement)

Train seulement : `seal.load_test` n'est pas appelé. Les FPR de test ci-dessous sont recopiés de `outputs/baselines/results_test.csv`, pour référence seulement. Aucun choix n'en découle.

Biais connu : les features ont été sélectionnées sur tout le train avant le découpage, ce qui rend ces scores optimistes (corrigé à l'étape 7).

La similarité porte sur la présence ou l'absence des features retenues, pas sur la trace complète.

### A. Doublons et plus proches voisins

833 traces Normal, 780 contenus distincts, 22 groupe(s) de doublons exacts, 75 trace(s) concernée(s).

| n | Comparaison | Traces | q50 | q90 | q99 |
| --- | --- | --- | --- | --- | --- |
| 3 | normal_vs_normal | 833 | 0.603 | 1.000 | 1.000 |
| 3 | attaque_vs_autre_dossier_famille | 505 | 0.651 | 1.000 | 1.000 |
| 3 | attaque_vs_normal | 505 | 0.222 | 0.457 | 0.952 |
| 5 | normal_vs_normal | 833 | 0.505 | 1.000 | 1.000 |
| 5 | attaque_vs_autre_dossier_famille | 505 | 0.377 | 0.894 | 1.000 |
| 5 | attaque_vs_normal | 505 | 0.130 | 0.311 | 0.961 |
| 7 | normal_vs_normal | 833 | 0.438 | 1.000 | 1.000 |
| 7 | attaque_vs_autre_dossier_famille | 505 | 0.277 | 0.697 | 1.000 |
| 7 | attaque_vs_normal | 505 | 0.050 | 0.267 | 0.965 |

### B. CV groupée par similarité

| n | Groupes | Groupes Normal | Plus grande composante | CV faite | Modèle | FPR | AUC | Bal-acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | trace | 833 | 1 (0.1%) | oui | LogisticRegression | 0.060 ± 0.019 | 0.975 ± 0.010 | 0.641 ± 0.043 |
| 3 | trace | 833 | 1 (0.1%) | oui | RandomForest | 0.041 ± 0.019 | 0.986 ± 0.009 | 0.673 ± 0.067 |
| 3 | tau=0.9 | 712 | 8 (1.0%) | oui | LogisticRegression | 0.067 ± 0.021 | 0.977 ± 0.011 | 0.647 ± 0.052 |
| 3 | tau=0.9 | 712 | 8 (1.0%) | oui | RandomForest | 0.042 ± 0.022 | 0.981 ± 0.018 | 0.665 ± 0.034 |
| 3 | tau=0.7 | 581 | 37 (4.4%) | oui | LogisticRegression | 0.080 ± 0.040 | 0.973 ± 0.013 | 0.632 ± 0.034 |
| 3 | tau=0.7 | 581 | 37 (4.4%) | oui | RandomForest | 0.047 ± 0.024 | 0.982 ± 0.017 | 0.671 ± 0.050 |
| 5 | trace | 833 | 1 (0.1%) | oui | LogisticRegression | 0.047 ± 0.021 | 0.980 ± 0.011 | 0.639 ± 0.024 |
| 5 | trace | 833 | 1 (0.1%) | oui | RandomForest | 0.036 ± 0.018 | 0.975 ± 0.012 | 0.629 ± 0.070 |
| 5 | tau=0.9 | 723 | 10 (1.2%) | oui | LogisticRegression | 0.056 ± 0.023 | 0.976 ± 0.006 | 0.655 ± 0.042 |
| 5 | tau=0.9 | 723 | 10 (1.2%) | oui | RandomForest | 0.037 ± 0.014 | 0.972 ± 0.007 | 0.629 ± 0.040 |
| 5 | tau=0.7 | 631 | 28 (3.4%) | oui | LogisticRegression | 0.061 ± 0.010 | 0.976 ± 0.006 | 0.646 ± 0.039 |
| 5 | tau=0.7 | 631 | 28 (3.4%) | oui | RandomForest | 0.041 ± 0.022 | 0.971 ± 0.010 | 0.623 ± 0.028 |
| 7 | trace | 833 | 1 (0.1%) | oui | LogisticRegression | 0.073 ± 0.021 | 0.978 ± 0.009 | 0.607 ± 0.021 |
| 7 | trace | 833 | 1 (0.1%) | oui | RandomForest | 0.199 ± 0.051 | 0.932 ± 0.024 | 0.566 ± 0.035 |
| 7 | tau=0.9 | 736 | 8 (1.0%) | oui | LogisticRegression | 0.068 ± 0.027 | 0.980 ± 0.011 | 0.628 ± 0.031 |
| 7 | tau=0.9 | 736 | 8 (1.0%) | oui | RandomForest | 0.215 ± 0.047 | 0.933 ± 0.013 | 0.542 ± 0.038 |
| 7 | tau=0.7 | 653 | 28 (3.4%) | oui | LogisticRegression | 0.095 ± 0.043 | 0.968 ± 0.024 | 0.616 ± 0.031 |
| 7 | tau=0.7 | 653 | 28 (3.4%) | oui | RandomForest | 0.228 ± 0.066 | 0.921 ± 0.022 | 0.553 ± 0.044 |
| 3 | test connu (référence) | | | | LogisticRegression | 0.182 | non disponible | 0.617 |
| 3 | test connu (référence) | | | | RandomForest | 0.096 | non disponible | 0.660 |
| 5 | test connu (référence) | | | | LogisticRegression | 0.165 | non disponible | 0.667 |
| 5 | test connu (référence) | | | | RandomForest | 0.087 | non disponible | 0.590 |
| 7 | test connu (référence) | | | | LogisticRegression | 0.186 | non disponible | 0.607 |
| 7 | test connu (référence) | | | | RandomForest | 0.276 | non disponible | 0.549 |

### C. Courbe d'apprentissage des Normal (groupes = trace)

| n | Modèle | Fraction | Normales d'entraînement (moy.) | FPR | AUC |
| --- | --- | --- | --- | --- | --- |
| 3 | LogisticRegression | 0.25 | 166 | 0.140 ± 0.038 | 0.956 ± 0.018 |
| 3 | LogisticRegression | 0.5 | 333 | 0.084 ± 0.028 | 0.970 ± 0.013 |
| 3 | LogisticRegression | 0.75 | 499 | 0.070 ± 0.024 | 0.973 ± 0.011 |
| 3 | LogisticRegression | 1.0 | 666 | 0.060 ± 0.019 | 0.975 ± 0.010 |
| 3 | RandomForest | 0.25 | 166 | 0.061 ± 0.024 | 0.980 ± 0.009 |
| 3 | RandomForest | 0.5 | 333 | 0.047 ± 0.019 | 0.983 ± 0.009 |
| 3 | RandomForest | 0.75 | 499 | 0.043 ± 0.018 | 0.985 ± 0.008 |
| 3 | RandomForest | 1.0 | 666 | 0.041 ± 0.019 | 0.986 ± 0.009 |
| 5 | LogisticRegression | 0.25 | 166 | 0.138 ± 0.032 | 0.958 ± 0.019 |
| 5 | LogisticRegression | 0.5 | 333 | 0.082 ± 0.026 | 0.969 ± 0.018 |
| 5 | LogisticRegression | 0.75 | 499 | 0.064 ± 0.027 | 0.977 ± 0.013 |
| 5 | LogisticRegression | 1.0 | 666 | 0.047 ± 0.021 | 0.980 ± 0.011 |
| 5 | RandomForest | 0.25 | 166 | 0.044 ± 0.016 | 0.970 ± 0.013 |
| 5 | RandomForest | 0.5 | 333 | 0.038 ± 0.014 | 0.972 ± 0.012 |
| 5 | RandomForest | 0.75 | 499 | 0.038 ± 0.012 | 0.973 ± 0.012 |
| 5 | RandomForest | 1.0 | 666 | 0.036 ± 0.018 | 0.975 ± 0.012 |
| 7 | LogisticRegression | 0.25 | 166 | 0.179 ± 0.049 | 0.952 ± 0.013 |
| 7 | LogisticRegression | 0.5 | 333 | 0.103 ± 0.023 | 0.972 ± 0.006 |
| 7 | LogisticRegression | 0.75 | 499 | 0.083 ± 0.027 | 0.976 ± 0.008 |
| 7 | LogisticRegression | 1.0 | 666 | 0.073 ± 0.021 | 0.978 ± 0.009 |
| 7 | RandomForest | 0.25 | 166 | 0.285 ± 0.059 | 0.913 ± 0.036 |
| 7 | RandomForest | 0.5 | 333 | 0.239 ± 0.049 | 0.926 ± 0.025 |
| 7 | RandomForest | 0.75 | 499 | 0.208 ± 0.048 | 0.931 ± 0.025 |
| 7 | RandomForest | 1.0 | 666 | 0.199 ± 0.051 | 0.932 ± 0.024 |

Ces tables décrivent ce qui est observé. Elles ne testent aucune cause de l'écart entre le FPR de CV et le FPR de test.
