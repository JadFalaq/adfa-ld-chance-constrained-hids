"""Figures de la présentation, à partir des résultats DÉJÀ produits. Le test scellé et son cache ne sont jamais lus.

PNG à 300 dpi dans docs/figures/, couleurs fixes par modèle, et docs/figures/INDEX.md (sources des chiffres).
"""
import argparse
import ast
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy.sparse import load_npz  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from hids.evaluate import clopper_pearson  # noqa: E402
from hids.models import kappa_cantelli, kappa_gauss  # noqa: E402
from hids.report import write_run_info  # noqa: E402
from hids.training import load_frozen  # noqa: E402

DPI = 300
INK = "#333333"
GRID = "#e6e6e6"
REFERENCE = "#888888"
COLORS = {
    "class_cal": "#2a78d6", "class": "#1baf7a", "svc": "#eb6834", "rf": "#eda100", "stide": "#e87ba4",
    "hybrid": "#7a5fb0", "ls": "#5c5c5c", "tampon": "#0d366b", "cantelli": "#c8553d",
}
LABELS = {
    "class_cal|p=0.9|gaussian": "class_cal (p = 0,90)", "class_cal|p=0.8|gaussian": "class_cal (p = 0,80)",
    "class|p=0.9|gaussian": "class (p = 0,90)", "hybrid|p=0.9|gaussian": "hybrid (p = 0,90)",
    "svc": "SVM linéaire", "rf": "Forêt aléatoire", "stide": "STIDE", "ls|p=0.9|gaussian": "ls (provisoire)",
}
INDEX = []


def color(model):
    return COLORS.get(model.split("|")[0], INK)


def style(axis, title, xlabel, ylabel):
    axis.set_title(title, fontsize=11, color=INK, loc="left")
    axis.set_xlabel(xlabel, fontsize=10, color=INK)
    axis.set_ylabel(ylabel, fontsize=10, color=INK)
    axis.grid(color=GRID, linewidth=0.8, axis="y")
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(labelsize=9, colors=INK)


def save(figure, folder, name, caption, sources):
    figure.tight_layout()
    figure.savefig(folder / name, dpi=DPI)
    plt.close(figure)
    INDEX.append((name, caption, sources))


def interval(text):
    low, high = ast.literal_eval(text)
    return float(low), float(high)


def point_with_ci(axis, x, value, low, high, model, label=None, marker="o"):
    axis.errorbar([x], [value], yerr=[[value - low], [high - value]], fmt=marker, color=color(model), ecolor=color(model),
                  capsize=5, markersize=8, linewidth=2, label=label)


def figure_h1(folder, sealed):
    rows = sealed.set_index("modele")
    models = ["class_cal|p=0.9|gaussian", "class|p=0.9|gaussian", "hybrid|p=0.9|gaussian"]
    figure, axis = plt.subplots(figsize=(6.5, 4))
    for x, model in enumerate(models):
        low, high = interval(rows.loc[model, "S_normal_ic_trace"])
        point_with_ci(axis, x, float(rows.loc[model, "S_normal"]), low, high, model)
        axis.annotate(f"{float(rows.loc[model, 'S_normal']):.3f}".replace(".", ","), (x, high), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=INK)
    axis.axhline(0.87, color="#c8553d", linestyle="--", linewidth=1.5, label="Seuil de H1 : p − δ = 0,87")
    axis.axhline(0.90, color=REFERENCE, linestyle=":", linewidth=1.5, label="p = 0,90")
    axis.set_xticks(range(len(models)), [LABELS[m] for m in models])
    axis.set_xlim(-0.5, len(models) - 0.5)
    axis.legend(fontsize=8.5, frameon=False, loc="lower right")
    style(axis, "H1 : S_Normal sur le test scellé (IC exact à 95 %)", "", "S_Normal")
    save(figure, folder, "H1_S_normal_scelle.png",
         "H1 infirmée : S_Normal de class_cal (p = 0,90) vaut 0,834 [0,821 ; 0,847], sous le seuil pré-enregistré de 0,87. Deux autres modèles de chance, non visés par H1, sont montrés pour contexte (descriptif).",
         "outputs/final/par_modele.csv (colonnes S_normal, S_normal_ic_trace) ; docs/results_final.md:9")


def separation_values(models_dir, manifest):
    values = {}
    for row in manifest:
        if row["modele"].startswith("class_cal"):
            model = load_frozen(models_dir, row)["model"]
            values[row["modele"]] = (float(model.delta_ho_), float(model.kappa), row["statut"])
    return values


def figure_h2(folder, separations):
    names = [f"class_cal|p={p}|{rule}" for p in (0.8, 0.9, 0.95) for rule in ("gaussian", "cantelli")]
    figure, axis = plt.subplots(figsize=(7.5, 4))
    for x, name in enumerate(names):
        delta, kappa, status = separations[name]
        rule = name.split("|")[2]
        axis.bar(x, delta, width=0.55, color="#9ec5f4", edgecolor=COLORS["class_cal"], linewidth=1)
        axis.plot([x - 0.35, x + 0.35], [kappa, kappa], color=COLORS["cantelli"] if rule == "cantelli" else INK, linewidth=2.5)
        axis.annotate("abstention" if status == "ABSTENTION" else "faisable", (x, max(delta, kappa)), textcoords="offset points",
                      xytext=(0, 5), ha="center", fontsize=8, color=INK)
    axis.set_xticks(range(len(names)), [f"p = {n.split('|')[1][2:]}\n{n.split('|')[2]}" for n in names], fontsize=8.5)
    axis.bar([], [], color="#9ec5f4", edgecolor=COLORS["class_cal"], label="δ_ho (séparation calibrée, partie B du train)")
    axis.plot([], [], color=INK, linewidth=2.5, label="κ gaussien Φ⁻¹(p)")
    axis.plot([], [], color=COLORS["cantelli"], linewidth=2.5, label="κ Cantelli √(p/(1−p))")
    axis.legend(fontsize=8.5, frameon=False, loc="upper left")
    style(axis, "H2 : Cantelli infaisable, δ_ho < κ (modèles gelés, train)", "", "Valeur")
    save(figure, folder, "H2_cantelli_infaisable.png",
         "H2 non évaluable : pour la règle de Cantelli, la séparation calibrée δ_ho reste sous κ à tous les p, le modèle s'abstient. La règle gaussienne n'est faisable qu'à p = 0,80 et 0,90.",
         "outputs/models/*.pkl (attributs delta_ho_ et kappa, SHA-256 vérifiés) ; outputs/models/MANIFEST.json (statut)")


def figure_h3(folder, sealed, oof, exploration):
    rows = sealed.set_index("modele")
    name = "class_cal|p=0.9|gaussian"
    reference = oof.set_index("modele").loc[name]
    k_exploration = int(round(exploration["S_normal_exploration_descriptive"] * exploration["traces_exploration"]))
    points = [
        ("Train, hors pli\n(CV imbriquée)", float(reference["S_normal"]), float(reference["S_normal_low"]), float(reference["S_normal_high"]), "IC bootstrap par groupes"),
        ("Exploration\n(1000 normales)", exploration["S_normal_exploration_descriptive"],
         *clopper_pearson(k_exploration, exploration["traces_exploration"]), "IC exact"),
        ("Test scellé\n(3372 normales)", float(rows.loc[name, "S_normal"]), *interval(rows.loc[name, "S_normal_ic_trace"]), "IC exact"),
    ]
    figure, axis = plt.subplots(figsize=(6.5, 4))
    for x, (label, value, low, high, _) in enumerate(points):
        point_with_ci(axis, x, value, low, high, name)
        axis.annotate(f"{value:.3f}".replace(".", ","), (x, high), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=9, color=INK)
    axis.axhline(0.913 - 0.03, color="#c8553d", linestyle="--", linewidth=1.5, label="Seuil de H3 : 0,913 − 0,03 = 0,883")
    axis.axhline(0.90, color=REFERENCE, linestyle=":", linewidth=1.5, label="p = 0,90")
    axis.set_xticks(range(len(points)), [p[0] for p in points])
    axis.set_xlim(-0.5, len(points) - 0.5)
    axis.legend(fontsize=8.5, frameon=False, loc="lower left")
    style(axis, "H3 : le décalage se réplique (class_cal, p = 0,90)", "", "S_Normal")
    save(figure, folder, "H3_decalage.png",
         "H3 confirmée : S_Normal passe de 0,913 (train, hors pli) à 0,826 (exploration, descriptif) puis 0,834 (test scellé), sous le seuil de 0,883.",
         "outputs/results/oof_summary.csv (ligne class_cal|p=0.9|gaussian) ; outputs/exploration/verdict.json ; outputs/final/par_modele.csv")


def figure_h4(folder, models_dir, manifest, outputs):
    row = next(r for r in manifest if r["modele"] == "class_cal|p=0.9|gaussian")
    frozen = load_frozen(models_dir, row)
    unigram = load_npz(outputs / "representation_cv" / "unigram.npz").tocsr()
    lengths = np.load(outputs / "representation_cv" / "lengths.npy")
    y = pd.read_csv(outputs / "datasets" / "train_meta.csv")["label_binaire"].to_numpy()
    scores = frozen["model"].decision_function(frozen["preprocessor"].transform(unigram, lengths))
    figure, axis = plt.subplots(figsize=(7, 4))
    bins = np.linspace(min(scores.min(), -15), max(frozen["threshold"] + 2, scores.max()), 60)
    axis.hist(scores[y == 0], bins=bins, color=COLORS["class_cal"], alpha=0.7, label="Normales du train")
    axis.hist(scores[y == 1], bins=bins, color=COLORS["svc"], alpha=0.6, label="Attaques du train")
    axis.axvline(frozen["threshold"], color="#c8553d", linewidth=2, label=f"Seuil gelé à FPR 1 % : {frozen['threshold']:.1f}")
    axis.legend(fontsize=8.5, frameon=False)
    style(axis, "H4 non interprétable : seuil gelé hors de l'échelle du modèle", "Score f(x) du modèle gelé class_cal (p = 0,90)", "Traces")
    save(figure, folder, "H4_defaut_seuil.png",
         "Défaut de seuil découvert après l'ouverture : le seuil gelé (36,6) dépasse tous les scores du modèle final sur le train (normales ≤ 8,7). Rappel et FPR sont nuls au seuil, et H4 n'est pas interprétable. Diagnostic sur le train seulement.",
         "outputs/models/class_cal_p0.9_gaussian.pkl (seuil, SHA-256 vérifié) ; outputs/representation_cv/unigram.npz ; outputs/datasets/train_meta.csv")


def figure_h5(folder, exploration, separations):
    delta_gauss, kappa, _ = separations["class_cal|p=0.9|gaussian"]
    values = [("δ_ho, modèle\nprincipal", delta_gauss, COLORS["class_cal"]), ("δ_ho, variante\ntampon", exploration["delta_ho_tampon"], COLORS["tampon"])]
    figure, axis = plt.subplots(figsize=(6, 4))
    for x, (label, value, c) in enumerate(values):
        axis.bar(x, value, width=0.5, color=c)
        axis.annotate(f"{value:.2f}".replace(".", ","), (x, value), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=9, color=INK)
    axis.axhline(kappa, color=INK, linewidth=1.5, linestyle=":", label=f"κ = Φ⁻¹(0,90) = {kappa:.2f}")
    axis.axhline(exploration["kappa_prime"], color="#c8553d", linewidth=1.5, linestyle="--",
                 label=f"κ′ = κ + décalage ({exploration['decalage_sigma']:.2f} σ) = {exploration['kappa_prime']:.2f}")
    axis.set_xticks(range(len(values)), [v[0] for v in values])
    axis.legend(fontsize=8.5, frameon=False, loc="upper left")
    axis.set_ylim(0, exploration["kappa_prime"] * 1.3)
    style(axis, "H5 non évaluable : le tampon rend le modèle infaisable", "", "Valeur")
    save(figure, folder, "H5_tampon_infaisable.png",
         "La variante tampon exige δ_ho > κ′ = 2,14 ; δ_ho vaut 1,55 sur le train, le modèle s'abstient et H5 n'est pas évaluable.",
         "outputs/exploration/verdict.json (delta_ho_tampon, kappa_prime, decalage_sigma) ; outputs/models/class_cal_p0.9_gaussian.pkl (delta_ho_)")


def figure_rates(folder, oof_v2, sealed):
    models = ["class_cal|p=0.9|gaussian", "class|p=0.9|gaussian", "svc", "rf", "stide"]
    rows = oof_v2.set_index("modele")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [5, 2]})
    for x, model in enumerate(models):
        r = rows.loc[model]
        point_with_ci(axes[0], x - 0.12, r["rappel_fpr1"], r["rappel_fpr1_low"], r["rappel_fpr1_high"], model, marker="o")
        point_with_ci(axes[0], x + 0.12, r["fpr_au_seuil_train"], r["fpr_seuil_train_low"], r["fpr_seuil_train_high"], model, marker="s")
    axes[0].axhline(0.01, color=REFERENCE, linestyle=":", linewidth=1.2)
    axes[0].set_xticks(range(len(models)), [LABELS[m] for m in models], fontsize=8.5)
    axes[0].plot([], [], "o", color=INK, label="TPR (rappel) à FPR 1 %")
    axes[0].plot([], [], "s", color=INK, label="FPR au seuil lu sur le train")
    axes[0].legend(fontsize=8.5, frameon=False, loc="upper left")
    style(axes[0], "Train, CV imbriquée hors pli (seuil corrigé), IC par groupes", "", "Taux")
    sealed_rows = sealed.set_index("modele")
    for x, model in enumerate(["rf", "stide"]):
        r = sealed_rows.loc[model]
        point_with_ci(axes[1], x - 0.12, float(r["rappel_fpr1"]), *interval(r["rappel_ic"]), model, marker="o")
        point_with_ci(axes[1], x + 0.12, float(r["fpr_seuil"]), *interval(r["fpr_ic"]), model, marker="s")
    axes[1].axhline(0.01, color=REFERENCE, linestyle=":", linewidth=1.2)
    axes[1].set_xticks(range(2), [LABELS["rf"], LABELS["stide"]], fontsize=8.5)
    axes[1].set_xlim(-0.6, 1.6)
    axes[1].set_ylim(axes[0].get_ylim())
    style(axes[1], "Test scellé (non touchés\npar le défaut), IC exact", "", "")
    save(figure, folder, "taux_TPR_FPR.png",
         "TPR et FPR avec IC à 95 %. À gauche, la CV du train avec le seuil corrigé : le FPR est proche de la cible de 1 % (ligne pointillée). À droite, le test scellé, pour les seuls modèles non touchés par le défaut de seuil : le FPR dépasse la cible (7,9 % et 4,6 %), signe du décalage.",
         "outputs/results_v2/oof_summary.csv (rappel_fpr1, fpr_au_seuil_train et IC) ; outputs/final/par_modele.csv (rf, stide : rappel_ic, fpr_ic)")


def figure_baseline(folder, oof_v2, pr_auc):
    models = ["class_cal|p=0.9|gaussian", "class_cal|p=0.8|gaussian", "class|p=0.9|gaussian", "svc", "rf", "stide"]
    rows = oof_v2.set_index("modele")
    pr = pr_auc[pr_auc["famille"] == "toutes"].set_index("modele")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for x, model in enumerate(models):
        r = rows.loc[model]
        axes[0].bar(x, r["rappel_fpr1"], color=color(model), width=0.6)
        axes[0].errorbar([x], [r["rappel_fpr1"]], yerr=[[r["rappel_fpr1"] - r["rappel_fpr1_low"]], [r["rappel_fpr1_high"] - r["rappel_fpr1"]]], color=INK, capsize=4)
        p = pr.loc[model]
        axes[1].bar(x, p["pr_auc"], color=color(model), width=0.6)
        axes[1].errorbar([x], [p["pr_auc"]], yerr=[[p["pr_auc"] - p["ic_low"]], [p["ic_high"] - p["pr_auc"]]], color=INK, capsize=4)
    for axis in axes:
        axis.set_xticks(range(len(models)), [LABELS[m] for m in models], fontsize=8, rotation=20, ha="right")
        axis.set_ylim(0, 1.05)
    style(axes[0], "Rappel à FPR 1 % (IC par groupes)", "", "Rappel")
    style(axes[1], "PR-AUC, toutes familles (IC bootstrap)", "", "PR-AUC")
    save(figure, folder, "comparaison_baseline_SVM.png",
         "Comparaison au SVM linéaire standard et aux autres baselines, sur le train (CV imbriquée hors pli, seuil corrigé). class_cal fait à peu près jeu égal avec le SVM ; la forêt aléatoire domine.",
         "outputs/results_v2/oof_summary.csv ; outputs/extra_metrics/pr_auc_par_famille.csv (famille = toutes)")


def figure_coverage(folder, montecarlo, sealed, oof):
    table = montecarlo[(montecarlo["scenario"] == "aucun") & (montecarlo["N"] == 833) & (montecarlo["ratio"] >= 1.1)]
    figure, axis = plt.subplots(figsize=(6.8, 5))
    axis.plot([0.78, 1.0], [0.78, 1.0], color=REFERENCE, linewidth=1, label="S = p")
    for rule, model_color, offset in (("class+gaussian", COLORS["class_cal"], -0.004), ("class+cantelli", COLORS["cantelli"], 0.004)):
        part = table[table["modele"] == rule]
        values = part.melt(id_vars=["p"], value_vars=["S_minus", "S_plus"])
        summary = values.groupby("p")["value"].agg(["mean", "min", "max"])
        axis.errorbar(summary.index + offset, summary["mean"], yerr=[summary["mean"] - summary["min"], summary["max"] - summary["mean"]],
                      fmt="o-", color=model_color, capsize=4, linewidth=1.8,
                      label=f"Simulation, {rule.split('+')[1]} (moyenne, min-max sur {part['loi'].nunique()} lois)")
    rows = sealed.set_index("modele")
    reference = oof.set_index("modele")
    for p, name in ((0.8, "class_cal|p=0.8|gaussian"), (0.9, "class_cal|p=0.9|gaussian")):
        low, high = interval(rows.loc[name, "S_normal_ic_trace"])
        value = float(rows.loc[name, "S_normal"])
        axis.errorbar([p + 0.008], [value], yerr=[[value - low], [high - value]], fmt="D", color=INK, capsize=4,
                      label="ADFA-LD, test scellé (S_Normal, IC exact)" if p == 0.8 else None)
        r = reference.loc[name]
        axis.errorbar([p - 0.008], [r["S_normal"]], yerr=[[r["S_normal"] - r["S_normal_low"]], [r["S_normal_high"] - r["S_normal"]]],
                      fmt="^", color="#5c5c5c", capsize=4, label="ADFA-LD, train hors pli (S_Normal)" if p == 0.8 else None)
    axis.set_xlim(0.77, 0.97)
    axis.set_ylim(0.75, 1.01)
    axis.legend(fontsize=7.8, frameon=False, loc="lower right")
    style(axis, "Couverture empirique de la contrainte de chance", "Niveau visé p", "Fréquence de satisfaction S")
    axis.grid(color=GRID, linewidth=0.8)
    save(figure, folder, "couverture_contrainte_de_chance.png",
         "En simulation (cellules faisables, δ*/κ ≥ 1,1, N = 833), la règle gaussienne suit la diagonale et Cantelli est très conservateur. Sur ADFA-LD, S tient sur le train hors pli mais tombe sous p sur le test scellé.",
         "outputs/montecarlo/table.csv (grille v2) ; outputs/final/par_modele.csv ; outputs/results/oof_summary.csv")


def write_index(folder):
    lines = ["# Figures de la présentation", "",
             "Générées par `scripts/19_figures.py` (PNG 300 dpi) à partir de résultats déjà produits. Le test scellé et son cache ne sont pas relus.",
             "Couleurs fixes : class_cal bleu, class vert, SVM orange, forêt aléatoire jaune, STIDE rose, Cantelli rouge brique.", "",
             "| Figure | Légende | Sources des chiffres |", "| --- | --- | --- |"]
    lines += [f"| `{name}` | {caption} | {sources} |" for name, caption, sources in INDEX]
    (folder / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--outputs", type=Path, default=ROOT / "outputs")
    parser.add_argument("--folder", type=Path, default=ROOT / "docs" / "figures")
    args = parser.parse_args()
    start = time.perf_counter()
    config = yaml.safe_load(args.config.resolve().read_text(encoding="utf-8"))
    args.folder.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.formatter.use_locale"] = False
    sealed = pd.read_csv(args.outputs / "final" / "par_modele.csv")
    oof = pd.read_csv(args.outputs / "results" / "oof_summary.csv")
    oof_v2 = pd.read_csv(args.outputs / "results_v2" / "oof_summary.csv")
    exploration = json.loads((args.outputs / "exploration" / "verdict.json").read_text(encoding="utf-8"))
    models_dir = args.outputs / "models"
    manifest = json.loads((models_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    separations = separation_values(models_dir, manifest)
    figure_h1(args.folder, sealed)
    figure_h2(args.folder, separations)
    figure_h3(args.folder, sealed, oof, exploration)
    figure_h4(args.folder, models_dir, manifest, args.outputs)
    figure_h5(args.folder, exploration, separations)
    figure_rates(args.folder, oof_v2, sealed)
    figure_baseline(args.folder, oof_v2, pd.read_csv(args.outputs / "extra_metrics" / "pr_auc_par_famille.csv"))
    figure_coverage(args.folder, pd.read_csv(args.outputs / "montecarlo" / "table.csv"), sealed, oof)
    write_index(args.folder)
    write_run_info(args.outputs / "figures_run_info.json", config["seed"], time.perf_counter() - start, ("matplotlib", "numpy", "pandas"))
    print("\n".join(name for name, _, _ in INDEX))


if __name__ == "__main__":
    main()
