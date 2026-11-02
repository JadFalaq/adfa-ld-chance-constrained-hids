"""Classifieurs du devoir à hyperparamètres fixes et validation croisée groupée."""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from hids.data import NORMAL_CLASS

N_FOLDS = 5


def make_models(seed):
    """Fixés a priori. MultinomialNB n'a pas de class_weight."""
    return {
        "LinearSVC": LinearSVC(class_weight="balanced", max_iter=10000, random_state=seed),
        "LogisticRegression": LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
        "MultinomialNB": MultinomialNB(),
        "DecisionTree": DecisionTreeClassifier(class_weight="balanced", random_state=seed),
        "RandomForest": RandomForestClassifier(
            n_estimators=300, max_features="sqrt", class_weight="balanced", random_state=seed, n_jobs=-1
        ),
    }


def make_diag_model(name, seed, class_weight="balanced", max_iter=None):
    """Variante de make_models pour le diagnostic : mêmes paramètres sauf ceux indiqués."""
    model = make_models(seed)[name]
    model.set_params(class_weight=class_weight)
    if max_iter is not None:
        model.set_params(max_iter=max_iter)
    return model


def attack_score(model, X, normal=NORMAL_CLASS):
    """Score binaire : (max sur les classes d'attaque) moins (score Normal)."""
    scores = model.decision_function(X) if hasattr(model, "decision_function") else model.predict_proba(X)
    normal_index = list(model.classes_).index(normal)
    return np.delete(scores, normal_index, axis=1).max(axis=1) - scores[:, normal_index]


def cv_groups(meta):
    """Groupe = dossier d'attaque, ou identifiant de la trace pour le Normal."""
    is_normal = meta["classe"] == NORMAL_CLASS
    return np.where(is_normal, meta["trace_id"], meta["dossier"])


def group_splits(meta, groups, seed):
    splitter = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(meta)), meta["classe"], groups))


def cv_splits(meta, seed):
    return group_splits(meta, cv_groups(meta), seed)


def fit_recording_warnings(model, X, y):
    """Entraîne le modèle et renvoie les catégories d'avertissements émis, triées."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    return sorted({w.category.__name__ for w in caught})


def cross_validate(make_model, X, meta, seed):
    """Moyenne et écart-type par pli, plus les avertissements vus à l'entraînement."""
    y = meta["classe"].to_numpy()
    accuracy, balanced, seen = [], [], set()
    for train_index, val_index in cv_splits(meta, seed):
        model = make_model()
        seen.update(fit_recording_warnings(model, X[train_index], y[train_index]))
        pred = model.predict(X[val_index])
        accuracy.append(accuracy_score(y[val_index], pred))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            balanced.append(balanced_accuracy_score(y[val_index], pred))
        seen.update(w.category.__name__ for w in caught)
    return {
        "cv_accuracy": float(np.mean(accuracy)),
        "cv_accuracy_std": float(np.std(accuracy)),
        "cv_balanced_accuracy": float(np.mean(balanced)),
        "cv_balanced_accuracy_std": float(np.std(balanced)),
        "warnings": ";".join(sorted(seen)),
    }


def check_dataset(matrix, meta, expected_classes, n_columns=None):
    """Garde-fou : effectifs par classe, alignement matrice/métadonnées, nombre de colonnes."""
    found = meta["classe"].value_counts().to_dict()
    if found != expected_classes:
        raise AssertionError(f"Effectifs inattendus : {found}, attendus : {expected_classes}")
    if matrix.shape[0] != len(meta):
        raise AssertionError(f"{matrix.shape[0]} lignes pour {len(meta)} traces")
    if n_columns is not None and matrix.shape[1] != n_columns:
        raise AssertionError(f"{matrix.shape[1]} colonnes, {n_columns} attendues")


def stide_windows(tokens, width=6):
    """Fenêtres d'une trace, sous forme de tuples."""
    return [tuple(tokens[i : i + width]) for i in range(len(tokens) - width + 1)]


def stide_database(traces, width=6):
    """Ensemble des séquences normales d'entraînement."""
    return {window for tokens in traces for window in stide_windows(tokens, width)}


def stide_score(tokens, database, width=6):
    """Taux de non-appariement des fenêtres de la trace avec la base. Trace trop courte : 0."""
    windows = stide_windows(tokens, width)
    return sum(window not in database for window in windows) / len(windows) if windows else 0.0
