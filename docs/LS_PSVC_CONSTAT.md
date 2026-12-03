# Constat : mode `ls` comparé au LS-SVC probabiliste du rapport de TP

Constat établi le 2026-12-03, sans modifier le code. Le modèle `ls` gelé (`outputs/models/`, verrouillé par `docs/prereg.lock.json`) est inchangé.

## Les deux définitions

**Rapport de TP** (`~/Jad-projects/TPs_SVM/TPs El Afia/Rapport_TP1_TP4_SVM_probabiliste.pdf`, §1.3, texte extrait avec `gs -sDEVICE=txtwrite`, lignes relues : « 1.3 Version moindres carrés (LS-SVC probabiliste) ») :

$$
\min_{w,b,\xi}\ \tfrac12\|w\|^2 + \tfrac{C}{2}\sum_i\big(\xi_i^2 + \kappa^2\,w^\top\Sigma_i w\big)\quad\text{s.c.}\quad y_i(w^\top\bar x_i + b) = 1 - \xi_i .
$$

Le dual y est un système linéaire, avec M = I + Cκ²ΣΣ (somme des Σ_i) et un noyau de Mahalanobis Ω_ij = y_i y_j x̄_iᵀ M⁻¹ x̄_j.

**Code actuel** (`src/hids/models.py`, docstring de la classe, ligne 85, « DÉFINITION PROVISOIRE (D8) » ; objectif aux lignes 186 à 190 ; forme fermée aux lignes 169 à 184) :

$$
\min_{w,b}\ \tfrac12\|w\|^2 + \tfrac{\gamma}{2}\sum_i\Big[\big(1 - y_i(w^\top x_i + b)\big)^2 + w^\top\Sigma_{y_i} w\Big].
$$

## Comparaison

| Élément | Rapport de TP | Code | Conforme ? |
| --- | --- | --- | --- |
| Perte quadratique sur l'écart à la marge | ξ_i² sous l'égalité y_i f(x̄_i) = 1 − ξ_i | (1 − y_i f(x_i))² | **Oui** : en éliminant ξ_i, on obtient exactement ce terme |
| Poids de la perte | C/2 | γ/2 | **Oui** : même rôle, autre nom |
| Facteur de la pénalité de variance | **κ²** | **absent** | **Non** |
| Covariance | Σ_i, propre à chaque exemple (m mesures répétées par exemple dans les TP) | Σ_{y_i}, covariance de la classe | Écart **voulu** (décision D6) |
| Résolution | Dual, système linéaire de taille n + 1 | Primal, système linéaire de taille d + 1 (gradient annulé) | Équivalent à l'optimum ; testé contre `scipy.optimize.minimize` (`tests/test_models.py::test_h_least_squares_closed_form_matches_scipy`) |

## Conséquence de l'écart sur κ²

- **Le mode `ls` du code correspond à la formule du TP avec κ = 1,** quelle que soit la valeur de p. De manière équivalente, il correspond à la formule du TP appliquée à Σ/κ².
- **La pénalité de variance est sous-pondérée.** Pour le modèle gelé `ls|p=0.9|gaussian`, κ = Φ⁻¹(0,90) = 1,2816, donc κ² = 1,6424 : le code donne à la variance un poids 1,64 fois plus faible que le TP.
- **L'étiquette `p=0.9` du modèle gelé ne joue aucun rôle** dans son ajustement : p n'intervient pas dans la définition provisoire.
- **L'ajustement d'hyperparamètres compense en partie, mais pas exactement.** γ multiplie à la fois la perte et la variance, alors que κ² ne multiplie que la variance. Choisir un autre γ en CV ne reproduit donc pas l'effet de κ².

## Écart sur la covariance (voulu)

Dans les TP, chaque exemple est observé m fois, ce qui donne une Σ_i par exemple. Sur ADFA-LD, chaque trace est observée une seule fois : la seule covariance estimable est celle de la classe. C'est le mode `class` de D6, avec Σ_i = Σ_{y_i}. Cet écart est un choix documenté, pas une erreur.

## Statut

- **Constat : non conforme**, à cause du facteur κ² absent. Le reste est conforme, à la covariance de classe près, qui est voulue.
- **Code non corrigé,** conformément à la consigne. Le modèle `ls` gelé, ses résultats sur le test scellé (`docs/results_final.md`, ligne `ls|p=0.9|gaussian`) et ceux de la CV (`outputs/results_v2/oof_summary.csv`) restent ceux de la **définition provisoire**. Ils doivent être présentés comme tels. Aucune hypothèse H1 à H5 ne porte sur `ls`.
- **Correction possible plus tard, de façon additive :** un mode distinct, par exemple `ls_kappa`, avec le facteur κ² dans `scatter` (`src/hids/models.py`, ligne 175), évalué seulement sur le train. Le mode `ls` gelé ne serait pas touché.
