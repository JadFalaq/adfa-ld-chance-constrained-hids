# HIDS probabiliste sur ADFA-LD

SVM à contrainte de chance sur des comptes d'appels système, avec un volet devoir (étapes 0 à 3) et un volet recherche.

## Reproduire

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
make smoke       # mini-arborescence synthétique, tests/data_mini/
make reproduce   # tout le train et les simulations ; le test scellé n'est pas ouvert
```

Les données `ADFA-LD/` ne sont pas versionnées ; le dossier doit contenir `Attack_Data_Master`, `Training_Data_Master` et `Validation_Data_Master`.
L'étape 3 et la partie F, qui ont déjà consulté le test une fois, ne sont pas relancées par `make reproduce`.

## Ce qui est scellé

Tout accès au test passe par `hids.seal.load_test` et s'écrit dans `outputs/seal_log.jsonl`.

- 3372 normales de validation et les dossiers d'attaque 8 à 10 sont scellés (`purpose="final"`).
- `make final` exige `docs/prereg.lock.json`, qui exige `docs/USER_APPROVAL.txt`, créé par l'utilisateur.
- 1000 normales ont été ouvertes une fois en exploration (partie F). Tout le test a été ouvert pour le devoir (étape 3).

## Où sont les résultats

- `docs/RESULTATS_INDEX.md` : chaque résultat, avec son statut (confirmatoire, exploratoire ou descriptif).
- `docs/LOG.md` : journal, avec les résultats défavorables à égalité avec les favorables.
- `docs/DEVIATIONS.md` : écarts au plan et critères mal posés.
- `docs/DECISIONS_A_VALIDER.md` : décisions à valider.
- `docs/RAPPORT_FINAL.md` : rapport final du projet.
- `docs/RAPPORT_AUTONOME.md` : bilan du mode autonome.
- `docs/prereg.md` : pré-enregistrement en brouillon.
