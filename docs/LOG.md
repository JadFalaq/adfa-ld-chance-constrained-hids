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

## Étape 6 — Monte Carlo séparé (2026-11-01)

- Exécution : 6720 ajustements, 0 non optimal, 30 s sur 8 processus. Critères déclarés d'avance, non modifiés.
- **Alerte d'interprétation** : w est dégénéré (norme < 1e-6, slack proche de 1) dans toutes les répétitions de class+cantelli et, pour class+gaussian, dans 350 répétitions sur 840 à p=0,90 et 833 sur 840 à p=0,95. Aucune à p=0,80. Avec des covariances égales, w=0 est optimal dès que 2κ >= D, et la distance fixée est D=2,5, soit κ >= 1,25. S mesure alors un résidu numérique, pas un classifieur. Seul p=0,80 pour class+gaussian teste réellement la garantie.
- V1 (gaussien), respecté formellement sur 24/24 cellules. Cellules (d, N, p, classe, S, répétitions dégénérées) :
  - d=5, N=200, p=0.8, S_minus : S=0.7974, seuil 0.75, dégénérées 0/30
  - d=5, N=200, p=0.9, S_minus : S=0.8989, seuil 0.85, dégénérées 19/30
  - d=5, N=200, p=0.95, S_minus : S=0.9515, seuil 0.90, dégénérées 30/30
  - d=5, N=833, p=0.8, S_minus : S=0.7998, seuil 0.78, dégénérées 0/30
  - d=5, N=833, p=0.9, S_minus : S=0.9016, seuil 0.88, dégénérées 27/30
  - d=5, N=833, p=0.95, S_minus : S=0.9515, seuil 0.93, dégénérées 30/30
  - d=20, N=200, p=0.8, S_minus : S=0.7924, seuil 0.75, dégénérées 0/30
  - d=20, N=200, p=0.9, S_minus : S=0.8903, seuil 0.85, dégénérées 17/30
  - d=20, N=200, p=0.95, S_minus : S=0.9402, seuil 0.90, dégénérées 30/30
  - d=20, N=833, p=0.8, S_minus : S=0.7930, seuil 0.78, dégénérées 0/30
  - d=20, N=833, p=0.9, S_minus : S=0.8958, seuil 0.88, dégénérées 19/30
  - d=20, N=833, p=0.95, S_minus : S=0.9462, seuil 0.93, dégénérées 30/30
  - d=5, N=200, p=0.8, S_plus : S=0.7903, seuil 0.75, dégénérées 0/30
  - d=5, N=200, p=0.9, S_plus : S=0.8910, seuil 0.85, dégénérées 19/30
  - d=5, N=200, p=0.95, S_plus : S=0.9349, seuil 0.90, dégénérées 30/30
  - d=5, N=833, p=0.8, S_plus : S=0.8037, seuil 0.78, dégénérées 0/30
  - d=5, N=833, p=0.9, S_plus : S=0.9042, seuil 0.88, dégénérées 27/30
  - d=5, N=833, p=0.95, S_plus : S=0.9413, seuil 0.93, dégénérées 30/30
  - d=20, N=200, p=0.8, S_plus : S=0.7889, seuil 0.75, dégénérées 0/30
  - d=20, N=200, p=0.9, S_plus : S=0.8877, seuil 0.85, dégénérées 17/30
  - d=20, N=200, p=0.95, S_plus : S=0.9323, seuil 0.90, dégénérées 30/30
  - d=20, N=833, p=0.8, S_plus : S=0.7964, seuil 0.78, dégénérées 0/30
  - d=20, N=833, p=0.9, S_plus : S=0.8971, seuil 0.88, dégénérées 19/30
  - d=20, N=833, p=0.95, S_plus : S=0.9408, seuil 0.93, dégénérées 30/30
- V2 (Cantelli), ÉCHEC : 71/84 cellules en échec, et 30/30 répétitions dégénérées partout, y compris dans les 13 cellules qui passent. Ce critère n'est donc pas interprétable à D=2,5. Cellules en échec (loi, d, p, classe, S, borne basse) :
  - dirichlet_multinomial, d=5, p=0.8, S_minus : S=0.6518, borne 0.6343
  - dirichlet_multinomial, d=5, p=0.9, S_minus : S=0.0000, borne 0.0000
  - dirichlet_multinomial, d=5, p=0.95, S_minus : S=0.0000, borne 0.0000
  - dirichlet_multinomial, d=20, p=0.8, S_minus : S=0.0000, borne -0.0000
  - dirichlet_multinomial, d=20, p=0.9, S_minus : S=0.0000, borne 0.0000
  - dirichlet_multinomial, d=20, p=0.95, S_minus : S=0.0000, borne 0.0000
  - gaussian, d=5, p=0.9, S_minus : S=0.0380, borne 0.0309
  - gaussian, d=5, p=0.95, S_minus : S=0.0000, borne 0.0000
  - gaussian, d=20, p=0.9, S_minus : S=0.0054, borne 0.0038
  - gaussian, d=20, p=0.95, S_minus : S=0.0000, borne 0.0000
  - negbin_r2, d=5, p=0.9, S_minus : S=0.0000, borne 0.0000
  - negbin_r2, d=5, p=0.95, S_minus : S=0.0000, borne 0.0000
  - negbin_r2, d=20, p=0.9, S_minus : S=0.0000, borne 0.0000
  - negbin_r2, d=20, p=0.95, S_minus : S=0.0000, borne 0.0000
  - negbin_r20, d=5, p=0.9, S_minus : S=0.1185, borne 0.0995
  - negbin_r20, d=5, p=0.95, S_minus : S=0.0000, borne 0.0000
  - negbin_r20, d=20, p=0.9, S_minus : S=0.0005, borne 0.0004
  - negbin_r20, d=20, p=0.95, S_minus : S=0.0000, borne 0.0000
  - negbin_r5, d=5, p=0.9, S_minus : S=0.0000, borne 0.0000
  - negbin_r5, d=5, p=0.95, S_minus : S=0.0000, borne 0.0000
  - negbin_r5, d=20, p=0.9, S_minus : S=0.0000, borne 0.0000
  - negbin_r5, d=20, p=0.95, S_minus : S=0.0000, borne 0.0000
  - poisson, d=5, p=0.9, S_minus : S=0.1136, borne 0.0971
  - poisson, d=5, p=0.95, S_minus : S=0.0000, borne 0.0000
  - poisson, d=20, p=0.9, S_minus : S=0.0029, borne 0.0018
  - poisson, d=20, p=0.95, S_minus : S=0.0000, borne 0.0000
  - zinb, d=5, p=0.8, S_minus : S=0.1811, borne 0.0861
  - zinb, d=5, p=0.9, S_minus : S=0.0000, borne 0.0000
  - zinb, d=5, p=0.95, S_minus : S=0.0000, borne 0.0000
  - zinb, d=20, p=0.9, S_minus : S=0.0000, borne 0.0000
  - zinb, d=20, p=0.95, S_minus : S=0.0000, borne 0.0000
  - dirichlet_multinomial, d=5, p=0.9, S_plus : S=0.0000, borne 0.0000
  - dirichlet_multinomial, d=5, p=0.95, S_plus : S=0.0000, borne 0.0000
  - dirichlet_multinomial, d=20, p=0.8, S_plus : S=0.0108, borne 0.0029
  - dirichlet_multinomial, d=20, p=0.9, S_plus : S=0.0000, borne 0.0000
  - dirichlet_multinomial, d=20, p=0.95, S_plus : S=0.0000, borne 0.0000
  - gaussian, d=5, p=0.8, S_plus : S=0.7558, borne 0.7375
  - gaussian, d=5, p=0.9, S_plus : S=0.0000, borne 0.0000
  - gaussian, d=5, p=0.95, S_plus : S=0.0000, borne 0.0000
  - gaussian, d=20, p=0.8, S_plus : S=0.7752, borne 0.7569
  - gaussian, d=20, p=0.9, S_plus : S=0.0000, borne -0.0000
  - gaussian, d=20, p=0.95, S_plus : S=0.0000, borne 0.0000
  - negbin_r2, d=5, p=0.8, S_plus : S=0.3559, borne 0.3081
  - negbin_r2, d=5, p=0.9, S_plus : S=0.0000, borne 0.0000
  - negbin_r2, d=5, p=0.95, S_plus : S=0.0000, borne 0.0000
  - negbin_r2, d=20, p=0.8, S_plus : S=0.2768, borne 0.2263
  - negbin_r2, d=20, p=0.9, S_plus : S=0.0000, borne 0.0000
  - negbin_r2, d=20, p=0.95, S_plus : S=0.0000, borne 0.0000
  - negbin_r20, d=5, p=0.8, S_plus : S=0.5579, borne 0.5265
  - negbin_r20, d=5, p=0.9, S_plus : S=0.0000, borne 0.0000
  - negbin_r20, d=5, p=0.95, S_plus : S=0.0000, borne 0.0000
  - negbin_r20, d=20, p=0.8, S_plus : S=0.6735, borne 0.6507
  - negbin_r20, d=20, p=0.9, S_plus : S=0.0000, borne 0.0000
  - negbin_r20, d=20, p=0.95, S_plus : S=0.0000, borne 0.0000
  - negbin_r5, d=5, p=0.8, S_plus : S=0.4171, borne 0.3913
  - negbin_r5, d=5, p=0.9, S_plus : S=0.0000, borne 0.0000
  - negbin_r5, d=5, p=0.95, S_plus : S=0.0000, borne 0.0000
  - negbin_r5, d=20, p=0.8, S_plus : S=0.4925, borne 0.4550
  - negbin_r5, d=20, p=0.9, S_plus : S=0.0000, borne 0.0000
  - negbin_r5, d=20, p=0.95, S_plus : S=0.0000, borne 0.0000
  - poisson, d=5, p=0.8, S_plus : S=0.6402, borne 0.6106
  - poisson, d=5, p=0.9, S_plus : S=0.0000, borne 0.0000
  - poisson, d=5, p=0.95, S_plus : S=0.0000, borne 0.0000
  - poisson, d=20, p=0.8, S_plus : S=0.7114, borne 0.6877
  - poisson, d=20, p=0.9, S_plus : S=0.0000, borne 0.0000
  - poisson, d=20, p=0.95, S_plus : S=0.0000, borne 0.0000
  - zinb, d=5, p=0.9, S_plus : S=0.0000, borne 0.0000
  - zinb, d=5, p=0.95, S_plus : S=0.0000, borne 0.0000
  - zinb, d=20, p=0.8, S_plus : S=0.2723, borne 0.2193
  - zinb, d=20, p=0.9, S_plus : S=0.0000, borne 0.0000
  - zinb, d=20, p=0.95, S_plus : S=0.0000, borne 0.0000
- V3 (limite du gaussien) : 6 cellules, toutes à p=0,95 et 30/30 dégénérées, donc sans valeur de preuve sur la non-gaussianité. Aucune cellule à p=0,80 ou 0,90. L'attendu sur negbin r=2 et Dirichlet-multinomiale n'est donc ni confirmé ni infirmé.
  - dirichlet_multinomial, d=5, N=833, p=0.95, S_minus : S=0.8444
  - dirichlet_multinomial, d=20, N=833, p=0.95, S_minus : S=0.7129
  - dirichlet_multinomial, d=5, N=833, p=0.95, S_plus : S=0.8887
  - dirichlet_multinomial, d=20, N=833, p=0.95, S_plus : S=0.8185
  - negbin_r2, d=20, N=833, p=0.95, S_plus : S=0.9194
  - negbin_r5, d=20, N=833, p=0.95, S_plus : S=0.9267
- V4 (svc, sans seuil, avec ξ_y=0) : S de 0.728 à 0.905, indépendant de p par construction. Détail dans `outputs/montecarlo/verdict_v4.csv`.
- V5 (décalage, N=833, p=0,90), perte de S sur la classe -1 :
  - class+cantelli, dirichlet_multinomial, d=5, mean_shift_0.1 : perte 0.000, FPR 0.772 à 0.804
  - class+cantelli, dirichlet_multinomial, d=5, mean_shift_0.2 : perte 0.000, FPR 0.772 à 0.831
  - class+cantelli, dirichlet_multinomial, d=5, overdispersion_1.0 : perte 0.000, FPR 0.772 à 0.755
  - class+cantelli, dirichlet_multinomial, d=20, mean_shift_0.1 : perte 0.000, FPR 0.819 à 0.816
  - class+cantelli, dirichlet_multinomial, d=20, mean_shift_0.2 : perte 0.000, FPR 0.819 à 0.813
  - class+cantelli, dirichlet_multinomial, d=20, overdispersion_1.0 : perte 0.000, FPR 0.819 à 0.819
  - class+cantelli, gaussian, d=5, mean_shift_0.1 : perte 0.022, FPR 0.033 à 0.033
  - class+cantelli, gaussian, d=5, mean_shift_0.2 : perte 0.032, FPR 0.033 à 0.033
  - class+cantelli, gaussian, d=20, mean_shift_0.1 : perte 0.005, FPR 0.000 à 0.000
  - class+cantelli, gaussian, d=20, mean_shift_0.2 : perte 0.005, FPR 0.000 à 0.000
  - class+cantelli, negbin_r2, d=5, mean_shift_0.1 : perte 0.000, FPR 0.033 à 0.033
  - class+cantelli, negbin_r2, d=5, mean_shift_0.2 : perte 0.000, FPR 0.033 à 0.033
  - class+cantelli, negbin_r2, d=5, overdispersion_1.0 : perte 0.000, FPR 0.033 à 0.033
  - class+cantelli, negbin_r2, d=20, mean_shift_0.1 : perte 0.000, FPR 0.222 à 0.220
  - class+cantelli, negbin_r2, d=20, mean_shift_0.2 : perte 0.000, FPR 0.222 à 0.217
  - class+cantelli, negbin_r2, d=20, overdispersion_1.0 : perte 0.000, FPR 0.222 à 0.222
  - class+cantelli, negbin_r20, d=5, mean_shift_0.1 : perte 0.051, FPR 0.000 à 0.000
  - class+cantelli, negbin_r20, d=5, mean_shift_0.2 : perte 0.081, FPR 0.000 à 0.000
  - class+cantelli, negbin_r20, d=5, overdispersion_1.0 : perte -0.016, FPR 0.000 à 0.000
  - class+cantelli, negbin_r20, d=20, mean_shift_0.1 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, negbin_r20, d=20, mean_shift_0.2 : perte 0.001, FPR 0.000 à 0.000
  - class+cantelli, negbin_r20, d=20, overdispersion_1.0 : perte -0.000, FPR 0.000 à 0.000
  - class+cantelli, negbin_r5, d=5, mean_shift_0.1 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, negbin_r5, d=5, mean_shift_0.2 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, negbin_r5, d=5, overdispersion_1.0 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, negbin_r5, d=20, mean_shift_0.1 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, negbin_r5, d=20, mean_shift_0.2 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, negbin_r5, d=20, overdispersion_1.0 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, poisson, d=5, mean_shift_0.1 : perte 0.054, FPR 0.000 à 0.000
  - class+cantelli, poisson, d=5, mean_shift_0.2 : perte 0.084, FPR 0.000 à 0.000
  - class+cantelli, poisson, d=20, mean_shift_0.1 : perte 0.003, FPR 0.000 à 0.000
  - class+cantelli, poisson, d=20, mean_shift_0.2 : perte 0.003, FPR 0.000 à 0.000
  - class+cantelli, zinb, d=5, mean_shift_0.1 : perte 0.000, FPR 0.500 à 0.500
  - class+cantelli, zinb, d=5, mean_shift_0.2 : perte 0.000, FPR 0.500 à 0.500
  - class+cantelli, zinb, d=5, overdispersion_1.0 : perte 0.000, FPR 0.500 à 0.500
  - class+cantelli, zinb, d=20, mean_shift_0.1 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, zinb, d=20, mean_shift_0.2 : perte 0.000, FPR 0.000 à 0.000
  - class+cantelli, zinb, d=20, overdispersion_1.0 : perte 0.000, FPR 0.000 à 0.000
  - class+gaussian, dirichlet_multinomial, d=5, mean_shift_0.1 : perte -0.014, FPR 0.528 à 0.488
  - class+gaussian, dirichlet_multinomial, d=5, mean_shift_0.2 : perte -0.023, FPR 0.528 à 0.451
  - class+gaussian, dirichlet_multinomial, d=5, overdispersion_1.0 : perte 0.060, FPR 0.528 à 0.531
  - class+gaussian, dirichlet_multinomial, d=20, mean_shift_0.1 : perte -0.007, FPR 0.463 à 0.442
  - class+gaussian, dirichlet_multinomial, d=20, mean_shift_0.2 : perte -0.013, FPR 0.463 à 0.427
  - class+gaussian, dirichlet_multinomial, d=20, overdispersion_1.0 : perte 0.067, FPR 0.463 à 0.492
  - class+gaussian, gaussian, d=5, mean_shift_0.1 : perte 0.084, FPR 0.011 à 0.020
  - class+gaussian, gaussian, d=5, mean_shift_0.2 : perte 0.207, FPR 0.011 à 0.032
  - class+gaussian, gaussian, d=20, mean_shift_0.1 : perte 0.207, FPR 0.036 à 0.107
  - class+gaussian, gaussian, d=20, mean_shift_0.2 : perte 0.505, FPR 0.036 à 0.206
  - class+gaussian, negbin_r2, d=5, mean_shift_0.1 : perte 0.054, FPR 0.089 à 0.137
  - class+gaussian, negbin_r2, d=5, mean_shift_0.2 : perte 0.116, FPR 0.089 à 0.194
  - class+gaussian, negbin_r2, d=5, overdispersion_1.0 : perte 0.042, FPR 0.089 à 0.132
  - class+gaussian, negbin_r2, d=20, mean_shift_0.1 : perte 0.117, FPR 0.080 à 0.165
  - class+gaussian, negbin_r2, d=20, mean_shift_0.2 : perte 0.266, FPR 0.080 à 0.275
  - class+gaussian, negbin_r2, d=20, overdispersion_1.0 : perte 0.048, FPR 0.080 à 0.115
  - class+gaussian, negbin_r20, d=5, mean_shift_0.1 : perte 0.081, FPR 0.038 à 0.069
  - class+gaussian, negbin_r20, d=5, mean_shift_0.2 : perte 0.185, FPR 0.038 à 0.107
  - class+gaussian, negbin_r20, d=5, overdispersion_1.0 : perte 0.016, FPR 0.038 à 0.044
  - class+gaussian, negbin_r20, d=20, mean_shift_0.1 : perte 0.189, FPR 0.044 à 0.119
  - class+gaussian, negbin_r20, d=20, mean_shift_0.2 : perte 0.443, FPR 0.044 à 0.221
  - class+gaussian, negbin_r20, d=20, overdispersion_1.0 : perte 0.015, FPR 0.044 à 0.050
  - class+gaussian, negbin_r5, d=5, mean_shift_0.1 : perte 0.068, FPR 0.076 à 0.126
  - class+gaussian, negbin_r5, d=5, mean_shift_0.2 : perte 0.150, FPR 0.076 à 0.187
  - class+gaussian, negbin_r5, d=5, overdispersion_1.0 : perte 0.032, FPR 0.076 à 0.101
  - class+gaussian, negbin_r5, d=20, mean_shift_0.1 : perte 0.149, FPR 0.058 à 0.139
  - class+gaussian, negbin_r5, d=20, mean_shift_0.2 : perte 0.352, FPR 0.058 à 0.247
  - class+gaussian, negbin_r5, d=20, overdispersion_1.0 : perte 0.034, FPR 0.058 à 0.076
  - class+gaussian, poisson, d=5, mean_shift_0.1 : perte 0.088, FPR 0.026 à 0.047
  - class+gaussian, poisson, d=5, mean_shift_0.2 : perte 0.202, FPR 0.026 à 0.076
  - class+gaussian, poisson, d=20, mean_shift_0.1 : perte 0.206, FPR 0.036 à 0.105
  - class+gaussian, poisson, d=20, mean_shift_0.2 : perte 0.484, FPR 0.036 à 0.198
  - class+gaussian, zinb, d=5, mean_shift_0.1 : perte 0.042, FPR 0.026 à 0.044
  - class+gaussian, zinb, d=5, mean_shift_0.2 : perte 0.088, FPR 0.026 à 0.066
  - class+gaussian, zinb, d=5, overdispersion_1.0 : perte 0.030, FPR 0.026 à 0.050
  - class+gaussian, zinb, d=20, mean_shift_0.1 : perte 0.083, FPR 0.089 à 0.159
  - class+gaussian, zinb, d=20, mean_shift_0.2 : perte 0.185, FPR 0.089 à 0.249
  - class+gaussian, zinb, d=20, overdispersion_1.0 : perte 0.037, FPR 0.089 à 0.122
  - svc, dirichlet_multinomial, d=5, mean_shift_0.1 : perte -0.041, FPR 0.121 à 0.106
  - svc, dirichlet_multinomial, d=5, mean_shift_0.2 : perte -0.073, FPR 0.121 à 0.096
  - svc, dirichlet_multinomial, d=5, overdispersion_1.0 : perte 0.032, FPR 0.121 à 0.181
  - svc, dirichlet_multinomial, d=20, mean_shift_0.1 : perte -0.028, FPR 0.127 à 0.119
  - svc, dirichlet_multinomial, d=20, mean_shift_0.2 : perte -0.051, FPR 0.127 à 0.112
  - svc, dirichlet_multinomial, d=20, overdispersion_1.0 : perte 0.044, FPR 0.127 à 0.195
  - svc, gaussian, d=5, mean_shift_0.1 : perte 0.140, FPR 0.106 à 0.195
  - svc, gaussian, d=5, mean_shift_0.2 : perte 0.292, FPR 0.106 à 0.321
  - svc, gaussian, d=20, mean_shift_0.1 : perte 0.287, FPR 0.108 à 0.318
  - svc, gaussian, d=20, mean_shift_0.2 : perte 0.550, FPR 0.108 à 0.616
  - svc, negbin_r2, d=5, mean_shift_0.1 : perte 0.071, FPR 0.060 à 0.097
  - svc, negbin_r2, d=5, mean_shift_0.2 : perte 0.146, FPR 0.060 à 0.143
  - svc, negbin_r2, d=5, overdispersion_1.0 : perte 0.035, FPR 0.060 à 0.098
  - svc, negbin_r2, d=20, mean_shift_0.1 : perte 0.162, FPR 0.093 à 0.198
  - svc, negbin_r2, d=20, mean_shift_0.2 : perte 0.329, FPR 0.093 à 0.340
  - svc, negbin_r2, d=20, overdispersion_1.0 : perte 0.036, FPR 0.093 à 0.141
  - svc, negbin_r20, d=5, mean_shift_0.1 : perte 0.125, FPR 0.093 à 0.170
  - svc, negbin_r20, d=5, mean_shift_0.2 : perte 0.254, FPR 0.093 à 0.269
  - svc, negbin_r20, d=5, overdispersion_1.0 : perte 0.010, FPR 0.093 à 0.108
  - svc, negbin_r20, d=20, mean_shift_0.1 : perte 0.257, FPR 0.103 à 0.287
  - svc, negbin_r20, d=20, mean_shift_0.2 : perte 0.497, FPR 0.103 à 0.537
  - svc, negbin_r20, d=20, overdispersion_1.0 : perte 0.011, FPR 0.103 à 0.118
  - svc, negbin_r5, d=5, mean_shift_0.1 : perte 0.098, FPR 0.077 à 0.133
  - svc, negbin_r5, d=5, mean_shift_0.2 : perte 0.201, FPR 0.077 à 0.204
  - svc, negbin_r5, d=5, overdispersion_1.0 : perte 0.025, FPR 0.077 à 0.108
  - svc, negbin_r5, d=20, mean_shift_0.1 : perte 0.211, FPR 0.098 à 0.240
  - svc, negbin_r5, d=20, mean_shift_0.2 : perte 0.419, FPR 0.098 à 0.438
  - svc, negbin_r5, d=20, overdispersion_1.0 : perte 0.025, FPR 0.098 à 0.132
  - svc, poisson, d=5, mean_shift_0.1 : perte 0.139, FPR 0.096 à 0.181
  - svc, poisson, d=5, mean_shift_0.2 : perte 0.281, FPR 0.096 à 0.293
  - svc, poisson, d=20, mean_shift_0.1 : perte 0.281, FPR 0.106 à 0.310
  - svc, poisson, d=20, mean_shift_0.2 : perte 0.530, FPR 0.106 à 0.587
  - svc, zinb, d=5, mean_shift_0.1 : perte 0.039, FPR 0.015 à 0.026
  - svc, zinb, d=5, mean_shift_0.2 : perte 0.082, FPR 0.015 à 0.041
  - svc, zinb, d=5, overdispersion_1.0 : perte 0.029, FPR 0.015 à 0.033
  - svc, zinb, d=20, mean_shift_0.1 : perte 0.113, FPR 0.074 à 0.141
  - svc, zinb, d=20, mean_shift_0.2 : perte 0.233, FPR 0.074 à 0.230
  - svc, zinb, d=20, overdispersion_1.0 : perte 0.027, FPR 0.074 à 0.110
- Limite V5 : class+cantelli et une grande partie de class+gaussian sont dégénérés à p=0,90. Seul svc donne des pertes interprétables ici.
- P2 de l'étape 6 : le test (k) passe, mais à p=0,90 le w appris est dégénéré (norme de l'ordre de 1e-8). Il ne prouve la garantie qu'à p=0,80.
- v1 : non interprétable hors p = 0,80, cause : indice de séparation inférieur au seuil de faisabilité (voir étape 6b).
