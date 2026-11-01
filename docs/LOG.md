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
