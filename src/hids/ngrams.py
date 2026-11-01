"""Comptage des n-grammes d'appels système, trace par trace."""
import logging
from collections import Counter
from fractions import Fraction
from math import floor
from pathlib import Path

logger = logging.getLogger(__name__)


def read_tokens(path):
    """Lit une trace : liste d'appels système sous forme d'entiers."""
    return [int(token) for token in Path(path).read_text().split()]


def ngrams_of(tokens, n):
    """Renvoie les n-grammes (tuples) d'une seule trace, dans l'ordre d'apparition."""
    if n < 1:
        raise ValueError(f"n doit être strictement positif : {n}")
    return list(zip(*(tokens[offset:] for offset in range(n))))


def count_ngrams(paths, n):
    """Compte les n-grammes fichier par fichier, sans fenêtre à cheval sur deux fichiers.

    Un fichier de moins de n appels ne contribue pas et est journalisé.
    """
    total = Counter()
    for path in paths:
        tokens = read_tokens(path)
        if len(tokens) < n:
            logger.warning("Trace ignorée pour n=%d : %d appel(s) dans %s", n, len(tokens), path)
            continue
        total.update(ngrams_of(tokens, n))
    return total


def brute_force_count(tokens, n):
    """Version naïve de référence pour les tests, sans code commun avec ngrams_of."""
    counts = {}
    for start in range(len(tokens) - n + 1):
        window = []
        for position in range(start, start + n):
            window.append(tokens[position])
        key = tuple(window)
        counts[key] = counts.get(key, 0) + 1
    return Counter(counts)


def format_counts(counter):
    """Renvoie les lignes "265 168 168 -->3", par fréquence décroissante puis ordre numérique."""
    ordered = sorted(counter.items(), key=lambda item: (-item[1], item[0]))
    return [f"{' '.join(map(str, gram))} -->{count}" for gram, count in ordered]


def n_top(n_distinct, frac):
    """floor(frac × n_distinct), au moins 1 si la classe a un n-gramme. Calcul exact, sans flottant."""
    if n_distinct == 0:
        return 0
    return max(1, floor(Fraction(str(frac)) * n_distinct))


def document_frequency(paths, n):
    """Nombre de traces distinctes contenant chaque n-gramme."""
    support = Counter()
    for path in paths:
        support.update(set(ngrams_of(read_tokens(path), n)))
    return support


def top_fraction(counter, frac, support=None):
    """Renvoie les n-grammes les plus fréquents.

    Égalités départagées par ordre numérique, ou d'abord par `support` décroissant s'il est fourni.
    """
    support = support if support is not None else {}
    ordered = sorted(counter.items(), key=lambda item: (-item[1], -support.get(item[0], 0), item[0]))
    return [gram for gram, _ in ordered[: n_top(len(counter), frac)]]


def select_features(class_counters, frac, order, class_supports=None):
    """Union ordonnée des top par classe : liste de (n-gramme, classe d'origine, fréquence dans celle-ci).

    Un n-gramme présent dans plusieurs classes garde son premier rang.
    `class_supports` (par classe) active le départage par support de top_fraction.
    """
    features = {}
    for name in order:
        support = class_supports[name] if class_supports is not None else None
        for gram in top_fraction(class_counters[name], frac, support):
            if gram not in features:
                features[gram] = (gram, name, class_counters[name][gram])
    return list(features.values())


def tie_report(counter, frac, support=None):
    """Mesure les égalités au seuil du top : la sélection elle-même n'en dépend pas."""
    kept = top_fraction(counter, frac, support)
    last_frequency = counter[kept[-1]] if kept else 0
    same_frequency = sum(count == last_frequency for count in counter.values()) if kept else 0
    kept_at_frequency = sum(counter[gram] == last_frequency for gram in kept)
    return {
        "ngrammes_distincts": len(counter),
        "retenus": len(kept),
        "frequence_dernier_retenu": last_frequency,
        "ngrammes_meme_frequence": same_frequency,
        "coupes_par_departage": same_frequency - kept_at_frequency,
    }
