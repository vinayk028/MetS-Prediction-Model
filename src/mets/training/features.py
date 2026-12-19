"""Feature selection: correlation filter, then a genetic algorithm."""
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
from xgboost import XGBClassifier

from . import settings


def sparse_columns(X):
    missing = X.isna().mean()
    return missing[missing > settings.MAX_MISSING].index.tolist()


def correlation_filter(X, y):
    """Keep features related to the target, then remove near-duplicates.

    Returns (kept features, strongest first; {dropped: its near-duplicate}; |correlations|).
    """
    target_corr = X.corrwith(y).abs().sort_values(ascending=False)
    candidates = target_corr[target_corr > settings.MIN_TARGET_CORR].index
    pair_corr = X[candidates].corr().abs()
    kept, duplicates = [], {}
    for col in candidates:
        twin = next((k for k in kept if pair_corr.loc[col, k] > settings.MAX_PAIR_CORR), None)
        if twin:
            duplicates[col] = twin
        else:
            kept.append(col)
    return kept, duplicates, target_corr


def xgboost_model(n_estimators=60):
    """Fast model used to compare feature subsets. It handles missing values itself."""
    return XGBClassifier(n_estimators=n_estimators, max_depth=5, learning_rate=0.1,
                         max_bin=64, n_jobs=-1, random_state=settings.SEED)


def cv_fitness(X, y):
    """Fitness = cross-validated average precision minus a small cost per feature."""
    cv = StratifiedKFold(3, shuffle=True, random_state=settings.SEED)

    def fitness(mask):
        score = cross_val_score(xgboost_model(), X.loc[:, mask], y, cv=cv,
                                scoring="average_precision").mean()
        return score - settings.FEATURE_PENALTY * mask.sum()

    return fitness


def search_subsets(n_features, fitness, seed, cache=None):
    """Find the feature mask with the highest fitness. Returns (mask, score).

    Tournament selection, uniform crossover, bit-flip mutation, and the two best subsets
    always survive. Pass the same `cache` dict to several runs to avoid repeated scoring.
    """
    rng = np.random.default_rng(seed)
    cache = {} if cache is None else cache

    def score(mask):
        key = mask.tobytes()
        if key not in cache:
            cache[key] = fitness(mask) if mask.any() else -np.inf
        return cache[key]

    def tournament(pop, scores):
        picks = rng.choice(len(pop), size=3, replace=False)
        return pop[picks[np.argmax(scores[picks])]]

    pop = rng.random((settings.FEATURE_GA_POPULATION, n_features)) < 0.5
    pop[0] = True  # the filter's full output competes from the start
    best, best_score, stale = pop[0], -np.inf, 0
    for _ in range(settings.FEATURE_GA_GENERATIONS):
        scores = np.array([score(m) for m in pop])
        order = np.argsort(scores)[::-1]
        if scores[order[0]] > best_score:
            best, best_score, stale = pop[order[0]].copy(), scores[order[0]], 0
        else:
            stale += 1
            if stale >= settings.FEATURE_GA_PATIENCE:
                break
        children = [pop[i].copy() for i in order[:2]]
        while len(children) < settings.FEATURE_GA_POPULATION:
            a, b = tournament(pop, scores), tournament(pop, scores)
            child = np.where(rng.random(n_features) < 0.5, a, b)
            children.append(child ^ (rng.random(n_features) < 1.5 / n_features))
        pop = np.array(children)
    return best, float(best_score)


def select_features(X, y):
    """The full selection for one mode. X and y must be training data only."""
    kept, duplicates, target_corr = correlation_filter(X, y)
    print(f"{X.shape[1]} available -> {len(kept)} after correlation filter")
    fitness, cache, runs = cv_fitness(X[kept], y), {}, []
    for seed in settings.GA_SEEDS:
        mask, score = search_subsets(len(kept), fitness, seed, cache)
        runs.append((score, [f for f, m in zip(kept, mask) if m]))
        print(f"  GA seed {seed}: {len(runs[-1][1])} features, fitness {score:.4f}")
    best_score, best = max(runs, key=lambda r: r[0])
    return {
        "features": best,
        "ga_fitness": best_score,
        "ga_runs": [{"fitness": s, "features": f} for s, f in runs],
        "ga_votes": {f: sum(f in r[1] for r in runs) for f in kept},
        "filter_kept": kept,
        "near_duplicates_removed": duplicates,
        "target_correlation": target_corr.round(4).to_dict(),
    }
