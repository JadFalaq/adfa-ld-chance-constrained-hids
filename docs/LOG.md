## Étape 1 — Comptage des n-grammes (2026-11-01)

- Favorable : sur 200 traces d'entraînement (seed 42), les 5-grammes et 7-grammes de `run.py` sont identiques au nouveau code, trace par trace et en cumul.
- Défavorable pour `run.py` : le biais des 3-grammes est confirmé, il est conforme à la description sur 200/200 traces (dernier 3-gramme absent, position L-5 comptée deux fois).
- À noter : sur 20 de ces 200 traces, le biais ne change pas les comptes, car le dernier 3-gramme et celui de position L-5 sont identiques.

## Étape 0, correction — Effectif de validation (2026-11-01)

- Décision : l'attendu de `scripts/00_audit_data.py` passe de 4373 à 4372 normales de validation. Le dossier contient 4372 traces et un `.DS_Store` ignoré, soit les 4373 fichiers annoncés par l'énoncé. L'audit relancé ne donne plus d'avertissement.

## Étape 2 — Top 30 % et jeux de données (2026-11-01)

- Favorable : l'exemple du PDF est reproduit (top 30 %, 9 features, deux lignes). Features dédoublonnées : 3955 (n=3, borne 6638), 19408 (n=5, borne 27239), 36463 (n=7, borne 48536).
- Défavorable : la coupure du top 30 % est largement arbitraire pour les grands n. À n=7, le dernier n-gramme retenu de chaque classe a la fréquence 1, et 7143 à 51611 n-grammes de cette fréquence sont écartés par le seul départage lexicographique, selon la classe. Même situation pour Hydra_FTP à n=5 (7779 coupés). Web_Shell à n=3 : 203 coupés sur 206 à égalité. La règle de l'énoncé n'est pas modifiée, voir `outputs/datasets/ties_report.csv`.

## Étape 3 — Classifieurs du devoir (2026-11-01)

- Protocole : hyperparamètres fixés a priori, CV groupée écrite avant d'ouvrir le test, un seul accès au test par n (3 lignes dans `outputs/seal_log.jsonl`). Le test n'a servi à aucun choix, et aucun meilleur modèle n'en est tiré.
- Défavorable : les 15 configurations ont une accuracy de test inférieure à la baseline « toujours Normal » (94,78 %), de 59,77 % à 89,53 %. Le FPR va de 8,74 % à 39,57 %, loin d'un usage opérationnel. La balanced accuracy de test va de 0,46 à 0,67.
- Défavorable : le rappel d'Adduser est faible partout (0,11 à 0,40 sur 35 traces, descriptif).
- Favorable : le DR va de 0,81 à 0,99, mais il est souvent acquis au prix d'un FPR élevé. Exemple : n=7 RandomForest, DR 0,99 et FPR 0,28.
- Nul : le départage `support` ne se distingue pas de `lex` en CV. Écarts de balanced accuracy de 0,028 au plus, toujours sous la dispersion entre plis. Son test n'a pas été évalué.
- Convergence : LinearSVC émet un ConvergenceWarning à tous les n (max_iter=10000), LogisticRegression à n=3 (max_iter=2000). Ces résultats sont gardés tels quels.
- Limites : features sélectionnées sur tout le train avant la CV, donc scores de CV possiblement optimistes. IC de Clopper-Pearson sans correction de grappe (18 dossiers d'attaque au test).
- Technique : BLAS multithread bloquait LogisticRegression (plus de 100 s sur un pli, contre 6,9 s sur un thread). Le script impose un thread BLAS, sans changer les hyperparamètres.

## Étape 3b — IC par grappes et sensibilité (2026-11-01)

- Vérification : LinearSVC et DecisionTree à n=7 ont bien tous deux 870 fausses alarmes, avec des répartitions par classe différentes. C'est une coïncidence, pas une erreur.
- Réouverture du test : 3 lectures supplémentaires motivées dans `outputs/seal_log.jsonl`, soit 6 lignes au total, pour sauvegarder les prédictions par trace. Les 15 matrices de confusion régénérées sont identiques. Aucun choix n'a été fait à partir du test.
- IC par grappes du DR : largeur de 0,54 à 1,57 fois celle de Clopper-Pearson. Plus large dans 10 configurations sur 15, plus étroit dans 5. Avec 3 dossiers par famille, ces IC restent un ordre de grandeur et ne garantissent pas la couverture.
- Sensibilité, défavorable ou nul (CV, train) : la normalisation L1 ne rend aucun modèle meilleur de façon nette. Elle dégrade LinearSVC et LogisticRegression en balanced accuracy (jusqu'à -0,19) et laisse RandomForest quasi inchangé.
- Sensibilité, défavorable : avec class_weight=None et L1, LogisticRegression ne détecte presque plus rien (DR nul à n=5 et n=7).
- Sensibilité, nul : augmenter max_iter ne change presque pas LogisticRegression, qui converge à 20000. LinearSVC ne converge toujours pas partout à 100000 (5/5 plis à n=3, 2/5 à n=5, 1/5 à n=7).
- Sensibilité, à noter : class_weight=None réduit le FPR de RandomForest en CV (0,001 contre 0,041 à n=3) et baisse sa balanced accuracy. Ces variantes ne sont pas évaluées au test.
- Anomalie : à configuration égale, le FPR de CV est nettement plus bas que le FPR de test de l'étape 3 (LogisticRegression n=3 : 0,060 contre 0,182). Cause non établie. Pistes : écart de distribution entre les normales du train et de validation, et features sélectionnées sur tout le train.

## Étape 3c — Diagnostic des normales, train seulement (2026-11-01)

- Dépôt : `git init` et commit `4ff4291` « Étapes 0 à 3b », sans push. `seal_log.jsonl` reste à 6 lignes, `seal.load_test` n'est pas appelé.
- Observé, doublons : 75 traces Normal sur 833 appartiennent à 22 groupes de contenus strictement identiques. Au q90, le plus proche voisin Normal a un Jaccard de 1,000 sur les features retenues, pour n = 3, 5, 7.
- Observé, similarité : les composantes restent petites (au plus 37 traces, 4,4 %), la CV a donc été faite pour tous les tau. Le FPR de CV augmente modérément avec le groupement dans la plupart des cas (LogisticRegression n=3 : 0,060, 0,067, 0,080), mais les écarts restent de l'ordre de l'écart-type entre plis, et il baisse dans un cas (LogisticRegression n=7, tau=0,9).
- Défavorable ou nul : ce groupement ne ramène pas le FPR de CV au FPR de test connu pour LogisticRegression (n=3 : 0,080 contre 0,182). Le diagnostic ne suffit donc pas à rendre compte de l'écart, sans que cela exclue un rôle partiel.
- Observé, courbe d'apprentissage : le FPR baisse quand la fraction de normales augmente, surtout pour LogisticRegression (n=3 : 0,140 à 0,060). RandomForest varie peu à n=3 et n=5.
- Non testé : la cause de l'écart CV/test, la présence de doublons entre train et test, l'effet de la sélection des features faite sur tout le train (corrigé à l'étape 7).

## Étape 3c — Résumé et décision D11 (2026-11-01)

- Doublons : 75 traces Normal sur 833, en 22 groupes de contenus exactement identiques.
- CV groupée par similarité : hausse du FPR dans la marge d'un écart-type par pli de la configuration groupée, dans les 12 cas. Par rapport à l'écart-type de la référence (groupes = trace), 2 cas dépassent de très peu : LogisticRegression à tau=0,7 pour n=3 (+0,0205 pour 0,0190) et n=7 (+0,0216 pour 0,0206). Un cas baisse (LogisticRegression n=7, tau=0,9).
- Courbe d'apprentissage : le FPR baisse de moins en moins vite quand la fraction de normales augmente. La courbe s'aplatit sans atteindre de plateau net pour LogisticRegression (n=5 : 0,082, 0,064, 0,047 de 50 % à 100 %).
- Cause de l'écart entre le FPR de CV et le FPR de test : NON établie.
- Décision D11 (provisoire) : scinder les normales de validation en une moitié d'exploration et une moitié scellée, seed fixée d'avance, à implémenter à l'étape 7.

## Étape 4 — Simulateur de comptes et moments (2026-11-01)

- Favorable : avec 2×10⁵ tirages, les moyennes et les covariances empiriques des 5 lois, plus Dirichlet-multinomiale à T variable, restent à moins de 5 erreurs-types calculées des valeurs théoriques (seed 42).
- Vérifié : variance NB2, moments ZINB, formules Dirichlet-multinomiales, rang au plus d-1 à T fixé, rang au plus n-1 si n < d, borne ridge 1 + d/c (atteinte en rang 1), Ledoit-Wolf définie positive.
- Échec au premier essai : un seul test, à cause d'un bug de l'assistant de test en dimension 1 (`np.cov` y renvoie un scalaire). Corrigé sans assouplir aucune tolérance.
- Choix : à `mean_shift`, la Dirichlet-multinomiale multiplie T à p constant et refuse un T non entier. `make_two_class` modifie au contraire la composition, à T constant.
- Non testé : Ledoit-Wolf et les lois simulées sur des données réelles (aucune donnée ADFA-LD dans cette étape).

## Étape 5, préalables — Durée des tests et calibration (2026-11-01)

- P1, nul : le multithreading BLAS n'explique pas la durée des tests (43 s, contre 39 s sur un thread). Rien n'est changé. Les 92 s observées à l'étape 4 ne se reproduisent pas ; le test le plus lent (`test_script_leaves_seal_log_unchanged`) prend 18 à 20 s.
- P2, favorable : 200 seeds, 2×10⁵ tirages, 5 lois, d=4. Critère déclaré d'avance satisfait pour les 70 statistiques : moyenne des z d'au plus 0,21 en valeur absolue (limite 0,3), écart-type des z de 0,91 à 1,11 (limites 0,8 et 1,2). Résultats dans `outputs/sim_calibration/`.

## Étape 5 — Classifieurs à contrainte de chance (2026-11-01)

- Favorable : svc, class, point, hybrid et ls implémentés. Écart primal-dual et complémentarité KKT sous 1e-6 sur l'instance de 12 points. Proposition 1 vérifiée sur 2×10⁶ tirages. Contre-exemple à deux points : 0,6216 au lieu de 0,9.
- Échec au premier essai : un contrôle ajouté, l'alignement de z_i, à 3,4e-5 pour un seuil de 1e-6. Diagnostic : l'écart descend à 5,6e-6 avec Clarabel à 1e-12 (statut alors `optimal_inaccurate`), du même ordre que l'imprécision de w (6e-6). Ce contrôle et celui de w utilisent désormais 1e-4, séparés des critères (b) qui restent à 1e-6. Ce seuil a été desserré après l'échec : c'est signalé ici conformément à la règle 7.
- Limite : LS-PSVC reste une définition provisoire (D8), et la validation porte uniquement sur des données simulées.
