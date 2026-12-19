"""The training stages behind train.py.

Everything is fitted on the training split. Validation compares the options.
The test split is scored once, by run_test.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from .. import config as cfg
from ..criteria import has_mets
from ..model import CriteriaModel, encode_patients
from . import settings
from .baselines import STRUCTURES, BaselineModel, hill_climb, naive_bayes, tree_augmented
from .calibration import learn_calibration
from .cutoffs import learn_cutoffs
from .data import complete_rows, hide_labs, load_split
from .evaluate import auc_difference, cutoff_for_recall, metrics, scenario_report
from .features import select_features, sparse_columns, xgboost_model
from .link_search import LinkScorer, genetic_search, greedy_search


def save_report(rows, path):
    """Round, save and print a table of results."""
    report = pd.DataFrame(rows).round(4)
    path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(path, index=False)
    print(f"\n{path.relative_to(cfg.ROOT)}:\n{report.to_string(index=False)}")


def save_json(data, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


# --- features ---

def run_features():
    """Choose the features with a correlation filter and a genetic algorithm."""
    train, val = load_split("train"), load_split("val")
    sparse = sparse_columns(train.drop(columns=cfg.TARGET))
    print("Dropped as too sparse:", sparse)

    selected, rows = {}, []
    for mode, excluded in settings.MODES.items():
        print(f"\n=== {mode} ===")
        X = train.drop(columns=[cfg.TARGET, *sparse, *excluded])
        result = select_features(X, train[cfg.TARGET])
        selected[mode] = result
        kept, best = result["filter_kept"], result["features"]
        for name, features in {
            "all available": list(X.columns),
            "correlation filter": kept,
            f"filter, top {len(best)} only": kept[: len(best)],
            "filter + GA": best,
        }.items():
            model = xgboost_model(200).fit(train[features], train[cfg.TARGET])
            p = model.predict_proba(val[features])[:, 1]
            rows.append({"mode": mode, "features": name, "n": len(features),
                         **metrics(val[cfg.TARGET], p)})
        print(f"Chosen (GA runs out of {len(settings.GA_SEEDS)} that chose each):")
        for feature in best:
            print(f"  {result['ga_votes'][feature]}  {feature}")

    save_json({"sparse_dropped": sparse, "modes": selected},
              settings.FEATURES_DIR / "selected_features.json")
    save_report(rows, settings.FEATURES_DIR / "validation_report.csv")


def stable_features():
    """The screening features that every GA run agreed on."""
    with open(settings.FEATURES_DIR / "selected_features.json", encoding="utf-8") as f:
        votes = json.load(f)["modes"]["screening"]["ga_votes"]
    return [f for f, n in votes.items() if n == len(settings.GA_SEEDS)]


# --- baselines ---

def run_baselines():
    """Score ordinary Bayesian networks and XGBoost, for comparison with the main model."""
    train, val, features = load_split("train"), load_split("val"), stable_features()
    rows = []
    folds = StratifiedKFold(settings.CV_FOLDS, shuffle=True, random_state=settings.SEED)
    for name, learn_structure in STRUCTURES.items():
        aucs = []
        for fit, held_out in folds.split(train, train[cfg.TARGET]):
            fold = train.iloc[held_out]
            p = BaselineModel(train.iloc[fit], features, learn_structure).predict_proba(fold)
            aucs.append(metrics(fold[cfg.TARGET], p)["roc_auc"])
        model = BaselineModel(train, features, learn_structure)
        rows += baseline_rows(name, model.predict_proba, val, cv_auc=np.mean(aucs))

    # What a strong model that cannot be explained achieves on the same inputs.
    reference = xgboost_model(200).fit(train[features], train[cfg.TARGET])
    rows += baseline_rows(
        "xgboost (reference)",
        lambda data: reference.predict_proba(data.reindex(columns=features))[:, 1], val)
    save_report(rows, settings.BASELINES_DIR / "validation_report.csv")


def baseline_rows(name, predict, val, **extra):
    """Metrics for one model, with and without the optional blood tests."""
    y, rows = val[cfg.TARGET], []
    for inputs, data in {
        "all inputs": val,
        "no blood tests": val.drop(columns=settings.BASELINE_OPTIONAL_INPUTS),
    }.items():
        p = predict(data)
        at_recall = metrics(y, p, cutoff_for_recall(y, p, settings.TARGET_RECALL))
        rows.append({"model": name, "inputs": inputs, **extra, **metrics(y, p),
                     f"precision@{settings.TARGET_RECALL:.0%}recall": at_recall["precision"]})
    return rows


# --- model ---

def run_model():
    """Build the main model: check the rule, choose the links, calibrate, set the cutoff."""
    train, val = load_split("train"), load_split("val")
    learned, wrong = learn_cutoffs(train)
    print(f"Cutoffs learned from training data: {learned}, wrong labels: {wrong}")
    print("Same as the configured cutoffs:", learned == cfg.CUTOFFS,
          "| wrong labels on validation:", int((has_mets(val) != val[cfg.TARGET]).sum()), flush=True)

    networks, scores = search_links(train)
    models = {name: CriteriaModel.train(train, parents) for name, parents in networks.items()}
    winner, comparisons = choose_network(models, val)
    save_json({"learned_cutoffs": learned, "winner": winner, "comparisons": comparisons,
               **scores, "networks": networks}, settings.MODEL_DIR / "structure_search.json")
    save_report(structure_rows(models, train, val), settings.MODEL_DIR / "structure_report.csv")

    uncalibrated = models[winner]
    model = CriteriaModel(uncalibrated.bins, uncalibrated.cutoffs, uncalibrated.network,
                          learn_calibration(train, networks[winner]))
    # The hardest case sets the cutoff: no diagnostic labs and no optional blood tests.
    hardest = hide_labs(val, []).drop(columns=cfg.EXTRA_TESTS)
    model.cutoff = cutoff_for_recall(val[cfg.TARGET], model.predict_proba(hardest),
                                     settings.TARGET_RECALL)
    model.save(cfg.MODEL_PATH)
    save_report(scenario_report({"before": (uncalibrated, 0.5), "calibrated, 0.5": (model, 0.5),
                                 "calibrated, safer cutoff": (model, model.cutoff)}, val),
                settings.MODEL_DIR / "validation_report.csv")
    print(f"\nSaved the {winner} network. Higher-risk cutoff: {model.cutoff:.4f}")


def search_links(train):
    """Candidate networks {name: {feature: [parents]}}, and their scores on training folds."""
    codes = encode_patients(train)
    codes[cfg.TARGET] = train[cfg.TARGET]
    complete = complete_rows(codes)
    scorer = LinkScorer(complete)
    rng, plain = np.random.default_rng(settings.SEED), complete[[*cfg.BINS, cfg.TARGET]]
    nb, tan, hc = (scorer.from_parents(learn(plain, cfg.TARGET), rng)
                   for learn in (naive_bayes, tree_augmented, hill_climb))
    candidates = {"no feature links": nb, "tree_augmented": tan,
                  "greedy": greedy_search(scorer, [nb, tan])}
    print(f"Simple search: training score {scorer.auc(candidates['greedy']):.4f}", flush=True)
    runs = []
    for seed in settings.GA_SEEDS:
        # The GA does not start from the greedy result: that head start trapped every run there.
        evolved = genetic_search(scorer, [nb, tan, hc], seed)
        runs.append(greedy_search(scorer, [evolved]))  # finish with any single change that helps
        print(f"GA seed {seed}: training score {scorer.auc(runs[-1]):.4f}", flush=True)
    candidates["genetic"] = max(runs, key=scorer.fitness)

    # New folds show how much of each score is luck with the folds used by the search.
    fresh = LinkScorer(complete, seed=settings.SEED + 1)
    scores = {"search_score": {n: scorer.auc(s) for n, s in candidates.items()},
              "fresh_fold_score": {n: fresh.auc(s) for n, s in candidates.items()}}
    return {n: scorer.to_parents(s) for n, s in candidates.items()}, scores


def choose_network(models, val):
    """Smallest network first: a larger one must clearly predict better, with no labs, to win.

    Between networks of equal size the GA result is preferred.
    """
    no_labs = hide_labs(val, [])
    predictions = {n: m.predict_proba(no_labs) for n, m in models.items()}
    order = sorted(models, key=lambda n: (len(models[n].network.edges), n != "genetic"))
    winner, comparisons = order[0], []
    for name in order[1:]:
        gain, low, high = auc_difference(val[cfg.TARGET], predictions[name], predictions[winner])
        print(f"{name} vs {winner}: {gain:+.4f} (95% interval {low:+.4f} to {high:+.4f})")
        comparisons.append({"new": name, "current": winner, "gain": round(gain, 5),
                            "low": round(low, 5), "high": round(high, 5), "replaces": bool(low > 0)})
        if low > 0:
            winner = name
    return winner, comparisons


def structure_rows(models, train, val):
    """Validation metrics of every candidate network, beside XGBoost."""
    y, rows = val[cfg.TARGET], []
    for scenario, known in settings.LAB_SCENARIOS.items():
        data = hide_labs(val, known)
        for name, model in models.items():
            rows.append({"labs": scenario, "model": name, "links": len(model.network.edges),
                         **metrics(y, model.predict_proba(data))})
        # A separate strong model, trained for exactly this set of labs.
        columns = [*cfg.BINS, *known]
        reference = xgboost_model(200).fit(train[columns], train[cfg.TARGET])
        rows.append({"labs": scenario, "model": "xgboost (reference)",
                     **metrics(y, reference.predict_proba(val[columns])[:, 1])})
    return rows


# --- test ---

def run_test():
    """Score the test split. This is meant to happen once, so it refuses to run again."""
    path = settings.MODEL_DIR / "test_report.csv"
    if path.exists():
        raise SystemExit(f"The test split was already scored: see {path}. Tuning the model and "
                         "scoring again would make the result unreliable.")
    test, model = load_split("test"), CriteriaModel.load(cfg.MODEL_PATH)
    print(f"{len(test)} test patients, {test[cfg.TARGET].sum()} with MetS")
    save_report(scenario_report({"0.5 cutoff": (model, 0.5),
                                 "higher-risk cutoff": (model, model.cutoff)}, test), path)


STAGES = {"features": run_features, "baselines": run_baselines, "model": run_model,
          "test": run_test}
