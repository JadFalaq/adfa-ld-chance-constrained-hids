# SVM à contrainte de chance pour la détection d'intrusion sur ADFA-LD

Rapport final, version du 2026-11-28. Dépôt : tag `final-v1` (résultats scellés) et commits suivants.

## Résumé

Nous avons testé si un classifieur linéaire à contrainte de chance, appris sur des comptes d'appels système, garantit sur de nouvelles traces une fréquence de marge S(p) au moins égale à p.

- **En simulation, la garantie tient** dès que la séparation des classes dépasse le seuil de faisabilité. Elle se dégrade avec la dimension relative d/N, et un décalage de distribution la casse.
- **Sur ADFA-LD, elle ne tient pas sur le test scellé.** Le modèle principal (`class_cal`, règle gaussienne, p = 0,90) atteint S_Normal = 0,834, avec une borne inférieure unilatérale à 95 % de 0,823, sous le seuil pré-enregistré de 0,87 (H1 non démontrée). Le décalage entre train et validation, observé d'abord sur une moitié d'exploration, se réplique sur la moitié scellée (H3, H0 rejetée).
- **La règle de Cantelli est inapplicable** sur ces données : le modèle s'abstient, faute de séparation suffisante (H2 non évaluable).
- **Pour la détection pure, le modèle de chance n'apporte rien.** Il fait à peu près jeu égal avec un SVM linéaire, mais une forêt aléatoire fait nettement mieux. La comparaison confirmatoire (H4) est non interprétable, à cause d'un défaut de seuil découvert après l'ouverture du test.

## 1. Données et protocole

**ADFA-LD** (Australian Defence Force Academy Linux Dataset) : traces d'appels système d'un serveur Ubuntu.

| Ensemble | Normales | Attaques | Dossiers d'attaque |
| --- | --- | --- | --- |
| Entraînement | 833 | 505 (dossiers 1 à 7) | 42 |
| Exploration (D11) | 1000 | 0 | 0 |
| Test scellé | 3372 | 241 (dossiers 8 à 10) | 18 |

Le dossier de validation compte 4372 normales, et non 4373 : le 4373e fichier est un `.DS_Store`. Six familles d'attaque : Adduser, Hydra_FTP, Hydra_SSH, Java_Meterpreter, Meterpreter, Web_Shell.

**Règles appliquées partout :**
- Tout ce qui est appris (colonnes, moments, hyperparamètres, seuils) l'est sur l'entraînement seul.
- L'unité indépendante est la trace. Les validations croisées sont groupées : groupe = dossier pour une attaque, composante de similarité de Jaccard ≥ 0,9 pour une normale (712 groupes, au plus 8 traces).
- Tout accès au test passe par une porte unique qui journalise chaque appel. Le journal compte 12 lignes : l'ouverture du test du devoir (une ligne par n = 3, 5, 7), sa réouverture motivée pour sauvegarder les prédictions par trace (étape 3b, trois lignes), l'ouverture de la moitié d'exploration, trois refus d'accès au test scellé sans lecture, puis son ouverture unique et la ligne qui consigne le SHA-256 de sa sauvegarde.
- Les hypothèses, seuils et modèles ont été gelés par SHA-256 avant l'ouverture du test scellé (tag `prereg-v1`).

## 2. Volet devoir : n-grammes et classifieurs (étapes 0 à 3)

Les fréquences de 3, 5 et 7-grammes ont été recomptées et comparées au script d'origine, `run.py`. Ses 5 et 7-grammes sont exacts ; ses 3-grammes sont faux sur chaque trace (le dernier 3-gramme manque, celui de position L−5 est compté deux fois).

Les features du top 30 % donnent 3955, 19408 et 36463 colonnes pour n = 3, 5 et 7. À n = 7, la coupure tombe sur la fréquence 1 : la sélection y dépend surtout de l'ordre lexicographique des appels.

Sur le test du devoir (4372 normales, 241 attaques), aucun des 15 classifieurs ne bat la référence « toujours Normal » en accuracy (94,78 %). Les FPR vont de 8,7 % à 39,6 %. Sur le train, le FPR de validation croisée était nettement plus bas, et cet écart est le point de départ du volet recherche. Le groupement des normales par similarité ne l'explique pas à lui seul.

## 3. Modèle

Étiquettes y ∈ {+1 attaque, −1 normal}, score f(x) = wᵀx + b, marge Z = y f(x).

**Contrainte de chance par classe** (mode `class`) :

$$
\min_{w,b,\xi}\ \tfrac12\|w\|^2 + C(\xi_+ + \xi_-)\quad\text{s.c.}\quad y\,(w^\top\mu_y + b) \ge 1 - \xi_y + \kappa\,\|L_y^\top w\|,\ \ \xi_y \ge 0,
$$

où μ_y et Σ_y = L_y L_yᵀ (régularisée par ridge, Σ + c·tr(Σ)/d·I) sont estimés sur le train.

- **Règle gaussienne :** κ = Φ⁻¹(p), exacte si Z est gaussien (proposition 1, vérifiée sur 2×10⁶ tirages).
- **Règle de Cantelli :** κ = √(p/(1−p)), valable pour toute loi de moyenne et variance données.
- **Contre-exemple :** une loi à deux points de variance 1 donne une fréquence de 0,6216 au lieu de 0,9 avec la règle gaussienne.

**Faisabilité.** Avec l'indice de séparation

$$
\delta^* = \max_w\ w^\top(\mu_+ - \mu_-)\quad\text{s.c.}\quad \|L_+^\top w\| + \|L_-^\top w\| \le 1,
$$

le problème admet une solution w ≠ 0 si et seulement si δ* > κ. Sinon l'optimum est w = 0, ξ ≈ 1, et la marge mesurée n'a plus de sens. À covariances égales, δ* = D/2, où D est la distance de Mahalanobis.

**Mode calibré** (`class_cal`, modèle principal) : la direction est apprise par `class` sur une moitié A du train, puis le seuil et l'échelle sont calibrés sur la moitié B, indépendante. Avec u = wᵀx sur B, a_y et s_y ses moyennes et écarts-types par classe :

$$
\delta_{ho} = \frac{a_+ - a_-}{s_+ + s_-},\qquad g = \frac{a_+ - a_-}{2} - \kappa\,\frac{s_+ + s_-}{2},\qquad w_f = w/g,\ \ b_f = \Big(-\tfrac{a_+ + a_-}{2} + \kappa\,\tfrac{s_+ - s_-}{2}\Big)\Big/ g.
$$

Si δ_ho ≤ κ, le modèle **s'abstient** : c'est un résultat, pas une erreur.

**Fréquence de satisfaction.** S_y(p) est la fraction des traces de classe y telles que y f(x) ≥ 1 − ξ_y, avec ξ_y = 0 pour `class_cal` (donc y f(x) ≥ 1) et le ξ_y appris pour `class` et `hybrid`. Elle est calculée seulement quand le modèle ne s'abstient pas, et toujours rapportée avec le taux d'abstention.

## 4. Simulations (étapes 4 à 6d)

Les simulateurs (gaussien, Poisson, binomiale négative, Dirichlet-multinomiale, ZINB) reproduisent leurs moments théoriques. Sur 200 graines, la moyenne des scores z reste entre −0,21 et +0,21, et leur écart-type entre 0,91 et 1,11, pour 70 statistiques.

| Constat | Chiffres |
| --- | --- |
| Le seuil δ* > κ prédit la dégénérescence | 0 % de dégénérés sur 9711 répétitions à ratio δ*/κ ≥ 1,1 ; 100 % sur 2400 à ratio < 0,9 |
| La règle gaussienne tient en séparation suffisante, même sur lois non gaussiennes | 72 cellules sur 72 (cas gaussien) ; à N = 833, S reste au plus 0,018 sous p, toutes lois confondues |
| Cantelli est très conservateur | S moyen de 0,989 pour p de 0,80 à 0,95 |
| La garantie s'érode avec d/N | S − p ≈ −0,07 × d/N empiriquement (δ* = 3,5, p = 0,90) ; δ̂ surestime δ* de +46 % à d/N = 1 |
| La calibration sur échantillon indépendant corrige l'érosion | `class_cal` : S − p entre −0,018 et +0,001 hors abstention, au prix d'une abstention jusqu'à 48 % à δ* = 2 et d/N = 1 |
| Un décalage de moyenne casse la garantie | Perte de S jusqu'à 0,49 pour un décalage de 20 % (gaussien, d = 20) ; un κ plus grand sert de tampon |

## 5. Données réelles, entraînement seulement (parties A à E)

**Représentation.** Les configurations n-grammes s'abstiennent sur les 5 plis à p = 0,90 : δ_V vaut de 0,49 à 0,88, sous κ = 1,28. Seul l'**unigramme** (comptes des 150 appels, transformation log1p) est faisable, avec δ_V = 1,31 en moyenne sur ses variantes. La matrice de covariance n'est jamais de rang plein, même à d/N = 0,12.

**Comptes.** La binomiale négative est préférée à Poisson pour 98,3 % des appels (test du rapport de vraisemblance, correction de Holm), mais elle reste rejetée par le chi2 de Pearson pour 64,4 % d'entre eux. Les scores des modèles ne sont pas gaussiens : leur queue basse est plus lourde, ce qui est le côté défavorable à la garantie.

**Validation croisée imbriquée** (externe 5 plis, interne 3, 9 configurations par modèle). Le seuil à FPR 1 % est exprimé dans l'unité propre de chaque modèle (version corrigée après l'étape 13, section 7) :

| Modèle | Abstention | S_Normal | Rappel à FPR 1 % | FPR au seuil |
| --- | --- | --- | --- | --- |
| class_cal, gaussien, p = 0,80 | 0 % | 0,825 | 0,550 | 0,7 % |
| class_cal, gaussien, p = 0,90 | 20 % | 0,913 | 0,474 | 1,2 % |
| class_cal, Cantelli, tout p | 100 % | | | |
| class, gaussien, p = 0,90 | 0 % | 0,891 | 0,471 | 0,7 % |
| SVM linéaire | 0 % | 0,745 | 0,525 | 0,8 % |
| Forêt aléatoire | 0 % | | 0,828 | 1,3 % |
| STIDE | 0 % | | 0,210 | 0,7 % |

En leave-one-family-out, le rappel de `class_cal` tombe entre 0,165 et 0,426 selon la famille non vue, contre 0,603 à 0,904 pour la forêt aléatoire.

## 6. Moitié d'exploration (D11)

Une seule ouverture, sur 1000 normales de validation, sans attaque ni trace scellée. La projection du modèle gelé se décale de +0,86 écart-type dans le sens des fausses alarmes, et S_Normal passe de 0,908 (hors échantillon, train, configuration gelée dans tous les plis) à 0,826. La référence de H3, 0,913, vient de la validation croisée imbriquée ; l'écart entre les deux ne change aucun verdict. Cette mesure est descriptive : elle ne teste aucune cause.

Le tampon κ′ = κ + 0,86 = 2,14 rend le modèle infaisable (δ_ho = 1,55 < κ′) : il s'abstient.

## 7. Expérience décisive sur le test scellé (étape 13)

3372 normales scellées et 241 attaques, en une seule ouverture après gel (`prereg-v1`).

| Hypothèse | Résultat | Décision (Holm) |
| --- | --- | --- |
| **H1** : S_Normal ≥ p − δ = 0,87, `class_cal` gaussien p = 0,90 | S = 0,834, borne inférieure 0,823 | H0 non rejetée : **garantie non démontrée** |
| **H2** : idem avec Cantelli | Modèle en abstention | Critère d'abandon, non évaluable |
| **H3** : S_Normal scellé < 0,913 − 0,03 | S = 0,834, p < 0,001 | H0 rejetée : **le décalage se réplique** |
| **H4** : non-infériorité du rappel à FPR 1 % face au SVM (marge 0,05) | Différence brute −0,714 | **Non interprétable**, voir le défaut ci-dessous |
| **H5** : variante tampon | Modèle en abstention | Critère d'abandon, non évaluable |

H1 et H3 ont été formulées après la mesure sur la moitié d'exploration : le test scellé vaut réplication, pas découverte.

**Résultats descriptifs, sur le test scellé :**

| Modèle | S_Normal [IC exact] | S_Attack [IC par grappes] |
| --- | --- | --- |
| class_cal gaussien p = 0,90 | 0,834 [0,821 ; 0,847] | 0,863 [0,771 ; 0,935] |
| class_cal gaussien p = 0,80 | 0,791 [0,777 ; 0,805] | 0,763 [0,681 ; 0,835] |
| class gaussien p = 0,90 | 0,842 [0,829 ; 0,854] | 0,830 [0,736 ; 0,894] |
| hybrid gaussien p = 0,90 | 0,926 [0,916 ; 0,934] | 0,967 [0,906 ; 1,000] |

- Pour `class_cal` à p = 0,90, S par famille va de 0,657 (Adduser) à 0,950 (Meterpreter), sur 20 à 59 traces : c'est descriptif.
- S_Normal vaut 0,921 pour les traces contenant un appel rare du train (2265 traces), mais 0,658 pour les autres (1107 traces). La section 9 localise cet écart, sans en établir la cause.
- Les deux seuls modèles épargnés par le défaut de seuil sont la forêt aléatoire et STIDE. Leur FPR au seuil gelé dépasse la cible de 1 % : 7,9 % et 4,6 %, pour des rappels de 0,880 et 0,237. C'est un autre signe du décalage.
- La borne de Hoeffding vaut ε = 0,023. Les bornes de Rademacher dépassent 1 pour la plupart des modèles (6,7 pour `class_cal` à p = 0,90) et sont donc vides.

**Défaut découvert après l'ouverture.** Le seuil à FPR 1 % était lu sur les scores des modèles de la validation croisée interne, puis appliqué au modèle final réajusté sur tout le train. Or l'échelle d'un modèle linéaire change d'un ajustement à l'autre, et fortement pour `class_cal`, qui divise w par une marge calibrée. Résultat : un seuil gelé de 36,6 pour `class_cal` à p = 0,90, alors que les scores des normales du train ne dépassent pas 8,7, et un rappel et un FPR nuls. Le défaut touche tous les modèles linéaires, SVM compris : sur le train, la correction fait passer le rappel du SVM de 0,701 à 0,525. Il invalide donc H4 des deux côtés et les rappels à FPR 1 % des modèles linéaires, mais pas les S. Seuls la forêt aléatoire, dont les probabilités ont une échelle fixe, et STIDE sont épargnés. Conformément au pré-enregistrement, le test n'a pas été relu. Le code est corrigé pour la suite, et la validation croisée du train a été relancée (section 5).

## 8. Conclusions

1. **La garantie probabiliste de marge ne se transporte pas** de l'entraînement au test scellé sur ADFA-LD. L'échec s'accompagne d'un décalage mesurable entre les normales de l'entraînement et celles de la validation, répliqué sur la moitié scellée ; la cause de ce décalage n'est pas établie.
2. **Aucune règle de chance n'est utilisable avec une marge de sécurité.** La règle de Cantelli, qui protège contre l'écart à la normalité, est infaisable ici. Le tampon dimensionné sur le décalage mesuré l'est aussi.
3. **La faisabilité se prédit avant tout apprentissage** par δ* > κ. C'est le résultat méthodologique le plus robuste du travail, validé en simulation et cohérent avec toutes les abstentions observées sur données réelles.
4. **Pour la détection seule, une forêt aléatoire domine** le modèle de chance comme le SVM linéaire.

## 9. Analyse postérieure : où se loge le décalage

Cette analyse est **exploratoire et postérieure** : elle a été conçue après les résultats et n'utilise que le train et la moitié d'exploration déjà ouverte. Le test scellé n'a pas été relu.

| Strate (normales) | S train, hors pli | S exploration |
| --- | --- | --- |
| Avec appel rare du train | 0,924 (357 traces) | 0,915 (662 traces) |
| Sans appel rare du train | 0,890 (309 traces) | **0,651** (338 traces) |

- **Le décalage se loge entièrement dans les traces sans appel rare.** Les traces qui contiennent un appel rare restent stables.
- **La longueur n'explique pas l'écart :** S chute dans les trois tranches de longueur. En régression logistique, la présence d'un appel rare a un coefficient de 1,82 [1,46 ; 2,18], contre -0,19 [-0,39 ; 0,01] pour log(longueur).
- **La composition non plus :** la part de traces avec appel rare augmente en exploration, ce qui devrait améliorer S.
- **Signature :** le score moyen des traces sans appel rare se déplace de +3,9 vers l'attaque. Le déplacement vient d'appels courants : moins de pread64 (180) et de brk (45), deux appels que le modèle associe au normal, et plus de _newselect (142) et de time (13), associés à l'attaque, en supposant la table i386.

**Hypothèse, non testée :** la présence d'un appel rare signale des programmes au profil stable, tandis que les traces sans appel rare de la validation viennent d'un autre mélange de programmes. ADFA-LD ne contient pas d'identifiant de programme, ce qui empêche de le vérifier directement.

## 10. Perspectives

Toute amélioration doit être développée sur le train et validée sur des **données nouvelles**, jamais sur le test scellé, qui a déjà servi au test confirmatoire.

1. **Contraintes de chance robustes à la distribution.** Garantir S ≥ p pour toute loi dans un voisinage (boule de Wasserstein, moments incertains), au lieu de μ et Σ ponctuels. C'est la réponse théorique directe au décalage, là où le tampon mesuré κ′ s'est révélé infaisable.
2. **Représentation plus séparatrice.** L'unigramme a été retenu parce qu'il était le seul faisable. Une représentation qui augmente δ* (TF-IDF, n-grammes hachés, plongements de séquences) pourrait rendre la règle de Cantelli faisable. La forêt aléatoire, à 0,83 de rappel, montre que l'information existe.
3. **Exploiter la piste des appels rares.** Une strate « sans appel rare » traitée à part, ou des features de profil de programme (appels d'attente, lectures positionnées), pourraient réduire la sensibilité au décalage. À tester d'abord sur d'autres données.
4. **Calibration conforme et calibration sur les normales seules.** La première remplace l'hypothèse gaussienne par une garantie sans loi, sous échangeabilité. La seconde, sur une fenêtre de normales récentes, suivrait le décalage en déploiement, mais change la question de recherche.
5. **Validité externe sur LID-DS.** Elle teste si le décalage et la règle de faisabilité δ* > κ se retrouvent sur une autre collection, plus récente et avec des scénarios documentés.
6. **Compléments hors code :** la définition LS-PSVC du cours, la matrice de références (point 14 du plan), la rédaction complète des preuves (point 1).

## 11. Limites

- **Pas d'identifiant de session :** des quasi-doublons peuvent relier les moitiés d'exploration et scellée.
- **18 grappes d'attaque seulement :** les intervalles sur Attack sont larges et approximatifs.
- **Le test du devoir (étape 3) a été vu en entier avant le volet recherche.** Il n'a servi à aucun choix, mais le décalage qu'il montrait a orienté les questions posées.
- **La représentation retenue (unigramme) a été choisie** parce qu'elle est la seule faisable, pas pour sa performance de détection.
- **Le mode LS-PSVC repose sur une définition provisoire**, à remplacer par celle du cours.
- **H4, test confirmatoire de l'utilité, est perdu** à cause du défaut de seuil.

## 12. Reproduction

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q            # 313 tests
make smoke                     # pipeline complet sur la mini-arborescence synthétique
make reproduce                 # train et simulations ; le test scellé n'est jamais rouvert
```

| Fichier | Contenu |
| --- | --- |
| `docs/results_final.md` | Toutes les lignes de l'expérience décisive |
| `docs/prereg.md`, `docs/prereg.lock.json` | Pré-enregistrement et verrou |
| `docs/LOG.md` | Journal complet, résultats défavorables compris |
| `docs/DEVIATIONS.md` | Écarts au plan et critères mal posés |
| `docs/RESULTATS_INDEX.md` | Index de toutes les tables et figures, avec leur statut |
| `outputs/report/traceability.json` | Versions, graines, SHA-256 des données et des modèles |
