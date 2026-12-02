# HIDS probabiliste sur ADFA-LD

SVM à contrainte de chance sur des comptes d'appels système, avec un volet devoir (étapes 0 à 3) et un volet recherche.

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

## État du test

Tout accès au test passe par `hids.seal.load_test` et s'écrit dans `outputs/seal_log.jsonl`.

- Le test du devoir a été ouvert à l'étape 3, et 1000 normales de validation l'ont été en exploration (partie F).
- Le test scellé (3372 normales et les dossiers d'attaque 8 à 10) a été ouvert une seule fois, le 2026-11-28, après le gel du pré-enregistrement (tag `prereg-v1`). Résultats : `docs/results_final.md`, tag `final-v1`.
- Une nouvelle ouverture est refusée par le code. `docs/prereg.md` garde le bandeau « PROPOSÉ » de sa rédaction, car il est verrouillé par SHA-256 ; l'approbation est dans `docs/USER_APPROVAL.txt`.

## Où sont les résultats

- `docs/RAPPORT_FINAL.md` : **rapport final, à lire en premier**.
- `docs/results_final.md` : toutes les lignes de l'expérience décisive.
- `docs/assignment_report.md` : volet devoir (classifieurs, IC, analyses de sensibilité).
- `docs/RESULTATS_INDEX.md` : chaque résultat, avec son statut (confirmatoire, exploratoire ou descriptif).
- `docs/LOG.md` : journal, avec les résultats défavorables à égalité avec les favorables.
- `docs/DEVIATIONS.md` : écarts au plan et critères mal posés.
- `docs/DECISIONS_A_VALIDER.md` : décisions à valider.
- `docs/RAPPORT_AUTONOME.md` : bilan du mode autonome.
- `docs/prereg.md` et `docs/prereg.lock.json` : pré-enregistrement et son verrou.

Les fichiers générés (`outputs/`, dont les jeux de données du devoir et les modèles gelés) ne sont pas versionnés : ils se régénèrent avec les scripts, sauf les modèles gelés, dont seuls les SHA-256 figurent dans `docs/prereg.lock.json`.
