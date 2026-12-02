# Bilan du mode autonome, parties A à K

Le test scellé n'a pas été ouvert. Le seul nouvel accès est celui de la moitié d'exploration (partie F).

## Ce qu'il faut retenir

1. **La garantie de chance n'est atteignable sur ces données que dans une représentation et à des p modérés.** Les n-grammes s'abstiennent partout à p = 0,90 ; Cantelli s'abstient partout en class_cal. Seul l'unigramme log1p est faisable, avec class_cal gaussian à p = 0,80 et 0,90.
2. **Le modèle principal est moins bon que les baselines pour détecter** (chiffres d'avant la correction du seuil, gonflés pour svc ; voir `RAPPORT_FINAL.md`, section 5) : rappel à FPR 1 % de 0,490 pour class_cal (p = 0,90), contre 0,701 pour svc et 0,828 pour RandomForest, en CV du train.
3. **Le décalage entre train et validation est réel.** Sur la moitié d'exploration, S_Normal tombe de 0,908 à 0,826, sous p - delta = 0,87. Le tampon qui devait le compenser s'abstient. Sa cause reste non établie.

## Par partie

| Partie | Statut | Tests (au commit) | Chiffres clés | Défavorable |
| --- | --- | --- | --- | --- |
| A, étape 7b | OK | 244 | Unigramme log1p retenu, score 1,095 | n-grammes en abstention totale à p = 0,90 ; Cantelli à 100 % |
| B, étape 8 | OK | 244 | NB préférée pour 98,3 % des appels, ZINB améliore l'AIC pour 30,5 % | Le chi2 rejette NB pour 64,4 % : aucun modèle ne décrit bien les comptes |
| C, étape 9 | OK | 250 | Normalité rejetée partout, queue basse plus lourde que le gaussien | class+cantelli sans score, 5 plis sur 5 dégénérés |
| D, étape 10 | OK | 259 | Noyaux JS et Hellinger positifs, KL non positive | Seuil JS sur paires normales : 2,8 % des attaques au-dessus |
| E, étape 12 | OK | 266 | 17 modèles gelés, 6 en ABSTENTION | class_cal sous rf et svc ; LOFO de 0,165 à 0,426 pour class_cal |
| F, D11 | OK | 271 | Décalage +0,861 sigma, S_Normal 0,826 | Tampon en ABSTENTION (delta_ho 1,547 < kappa' 2,143) |
| G, étape 11 | OK | 278 | Prereg en brouillon, freeze et évaluation finale testés, non exécutés | H2 et H5 déjà connues « non évaluables » |
| H, étape 14 | OK | 285 | Exploratoire : insertion de 10 % : rappel de class de 0,526 à 0,159 | Modèle robuste dégénéré sur comptes bruts |
| I, étape 15 | SKIPPED | sans objet | LID-DS absent, rien téléchargé | |
| J, étape 16 | OK | 289 | Index, traçabilité, `run_all.py`, venv vierge vérifié | `make reproduce` complet non relancé |
| K | OK | 289 | Ce bilan | |

## Critères déclarés d'avance

| Critère | Verdict | Chiffres |
| --- | --- | --- |
| E9 : rang après suppression | non confirmé | 73,1 % des lignes, seuil 80 % |
| E10 : standardisation et conditionnement | non confirmé | Division par 1,23, seuil 10 |
| Short-list | appliquée | Départage complété, voir les décisions à valider |
| Attendus de tests B, C, D, E, F, G, H | confirmés | Tous les tests passent, sans tolérance desserrée |
| Couverture de l'ellipse = 0,5603 (partie C) | mal posé | La valeur exacte est 0,5601 ; le test vérifie 0,5601 |
| 30 appels rares (partie B) | mal posé | Seuls 29 appels atteignent le seuil de 200 occurrences |

## Contrôles finaux

| Contrôle | Résultat |
| --- | --- |
| `seal_log.jsonl` | 7 lignes, 1 accès exploration, 0 final |
| `docs/prereg.lock.json` | absent |
| `docs/USER_APPROVAL.txt` | absent |
| `git log` | un commit par partie, sans push |
| `pytest -q` | 289 réussis |
| Venv vierge | installation depuis `requirements.txt`, 289 réussis, `--smoke` réussi |

## Écarts et décisions

Écarts : `docs/DEVIATIONS.md`. Décisions à valider : `docs/DECISIONS_A_VALIDER.md`, en particulier la lecture de l'unigramme dans `seal.load_test`, le départage de la short-list, et le gel des hyperparamètres de la CV interne.

## Limites

- Les résultats des parties A à H sont des CV du train ou des simulations, sauf le chiffre descriptif de la partie F. Aucune hypothèse confirmatoire n'est tranchée.
- La short-list et les hyperparamètres utilisent le train seulement ; le test du devoir (étape 3) n'a servi à aucun choix.
- `make reproduce` n'a pas été relancé en entier : chaque script l'a été séparément.

## Ce que l'utilisateur doit faire

1. Relire `docs/prereg.md` et `docs/DECISIONS_A_VALIDER.md`.
2. Créer `docs/USER_APPROVAL.txt`.
3. Lancer `scripts/11_freeze.py`, puis `scripts/13_final_eval.py --final`.

## Après le mode autonome : étape 13 (2026-11-28)

Test scellé ouvert une fois par l'utilisateur. H1 non démontrée (S_Normal 0,834 < 0,87), H3 rejetée (le décalage se réplique), H2 et H5 en abandon, H4 non interprétable à cause d'un défaut d'échelle du seuil gelé. Détails dans `docs/LOG.md` et `docs/results_final.md`.
