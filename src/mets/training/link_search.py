"""Search for the links that best predict MetS: a simple greedy search and a GA.

Both searches work with any scorer that offers fitness(structure).

The three lab criteria are linked to every included feature, and each feature may also depend
on a few other features. A structure is a tuple with one entry per feature: None if the
feature is left out, otherwise the sorted tuple of its parent feature indices. In short
helpers, s is a structure, f a feature index, and ps its parents.
"""
import numpy as np
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from .. import config as cfg
from ..criteria import BP_CRITERION, LAB_CRITERIA, WAIST_CRITERION
from ..network import conditional_table
from . import settings

MAX_FEATURE_PARENTS = settings.MAX_PARENTS - 1  # the criteria count as one


def rank_auc(y, p):
    """ROC AUC from ranks; same value as sklearn's, several times faster."""
    ranks, n_pos = rankdata(p), y.sum()
    return (ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * (len(y) - n_pos))


class LinkScorer:
    """Scores the links between features, fast enough to compare thousands of networks.

    A network is scored by how well it predicts MetS when labs are missing: the mean
    cross-validated ROC AUC with no labs, glucose only, and lipids only.

    With complete rows, the log probability of each pattern of the three lab criteria
    (8 possibilities) is a sum of one part per feature, and each part depends only on that
    feature and its parents. Parts are computed once and reused.
    """

    def __init__(self, codes, seed=settings.SEED):
        """codes: complete rows with features, all five criteria and the target."""
        self.features = [f for f in cfg.BINS if f in codes]
        self.required = [self.features.index(f) for f in (
            cfg.WAIST, cfg.GENDER, cfg.SBP, cfg.DBP, cfg.HYPERTENSION)]  # needed by the criteria
        self.X, self.y = codes[self.features].to_numpy(), codes[cfg.TARGET].to_numpy()
        self.cards = [len(cfg.BINS[f]) + 1 for f in self.features]
        self.labs = codes[LAB_CRITERIA].to_numpy()
        folds = StratifiedKFold(settings.CV_FOLDS, shuffle=True, random_state=seed)
        self.folds = list(folds.split(self.X, self.y))
        self.prior = np.empty((len(self.y), 8))
        for fit, held_out in self.folds:
            self.prior[held_out] = self._lab_log_prior(self.labs[fit])
        self.parts, self.aucs = {}, {}

        patterns = np.array(list(np.ndindex(2, 2, 2)))
        others = codes[[WAIST_CRITERION, BP_CRITERION]].sum(axis=1).to_numpy()
        is_mets = others[:, None] + patterns.sum(axis=1) >= cfg.CRITERIA_NEEDED
        diabetic = codes[cfg.DIABETES].to_numpy() == 1
        self.scenarios = {}
        for name, known in settings.LAB_SCENARIOS.items():
            if name == "all labs":
                continue  # always exactly right, whatever the links
            allowed = np.ones((len(self.y), 8), bool)
            for i, lab in enumerate(cfg.DIAGNOSTIC_LABS):
                # Past diabetes settles the glucose criterion even without a glucose result.
                seen = np.full(len(self.y), lab in known) | (diabetic if i == 0 else False)
                allowed &= ~seen[:, None] | (patterns[:, i] == self.labs[:, [i]])
            self.scenarios[name] = allowed.astype(float), (allowed & is_mets).astype(float)

    @staticmethod
    def _lab_log_prior(labs):
        """log P(pattern) = P(glucose) P(TG | glucose) P(HDL | glucose, TG), as in the network."""
        glucose, tg, hdl = (conditional_table(labs[:, :n], [2] * n) for n in (1, 2, 3))
        return np.log(glucose[:, None, None] * tg[:, :, None] * hdl).reshape(8)

    def part(self, feature, parents):
        """log P(feature | parents, lab pattern) for each row and each of the 8 patterns."""
        key = (feature, parents)
        if key not in self.parts:
            family = [*parents, feature]
            shape = [2, 2, 2] + [self.cards[f] for f in family]
            part = np.empty((len(self.y), 8))
            for fit, held_out in self.folds:
                table = conditional_table(
                    np.column_stack([self.labs[fit], self.X[fit][:, family]]), shape)
                table = np.log(table.reshape([8] + shape[3:]))
                part[held_out] = table[(slice(None), *self.X[held_out][:, family].T)].T
            self.parts[key] = part
        return self.parts[key]

    def probabilities(self, structure):
        """{scenario: P(MetS) for each row}, each row scored by folds that did not include it."""
        # The joint probability of each lab pattern and the patient's features.
        p = np.exp(self.prior + sum(self.part(f, ps) for f, ps in enumerate(structure)
                                    if ps is not None))
        return {name: np.einsum("ij,ij->i", p, mets) / np.einsum("ij,ij->i", p, allowed)
                for name, (allowed, mets) in self.scenarios.items()}

    def auc(self, structure):
        if structure not in self.aucs:
            self.aucs[structure] = np.mean(
                [rank_auc(self.y, p) for p in self.probabilities(structure).values()])
        return self.aucs[structure]

    def fitness(self, structure):
        if any(structure[f] is None for f in self.required):
            return -np.inf
        links = sum(1 + len(ps) for ps in structure if ps is not None)
        return self.auc(structure) - settings.LINK_COST * links

    # --- Conversion to and from the {node: [parents]} form used by the networks ---

    def to_parents(self, structure):
        return {self.features[f]: [*LAB_CRITERIA, *(self.features[p] for p in ps)]
                for f, ps in enumerate(structure) if ps is not None}

    def from_parents(self, parents, rng):
        """Adapt any network to our rules: limit the links per feature, no loops."""
        index = {f: i for i, f in enumerate(self.features)}
        structure = [
            None if f not in parents else
            tuple(sorted(index[p] for p in parents[f] if p != cfg.TARGET)[:MAX_FEATURE_PARENTS])
            for f in self.features]
        return repair_links(structure, rng)


def _stuck_in_loop(s):
    """Features left after repeatedly removing those with no remaining parents."""
    left = {f for f, ps in enumerate(s) if ps is not None}
    while True:
        free = {f for f in left if not left.intersection(s[f])}
        if not free:
            return left
        left -= free


def repair_links(s, rng):
    """Drop links to left-out features, then drop random links until no loop remains."""
    s = [None if ps is None else tuple(p for p in ps if s[p] is not None) for ps in s]
    while stuck := _stuck_in_loop(s):
        f = rng.choice(sorted(stuck))
        drop = rng.choice([p for p in s[f] if p in stuck])
        s[f] = tuple(p for p in s[f] if p != drop)
    return tuple(s)


def single_changes(s):
    """Every valid single change: add, remove or reverse a link, or toggle a feature."""
    def change(updates):
        return tuple(updates.get(f, ps) for f, ps in enumerate(s))

    def without(ps, p):
        return tuple(q for q in ps if q != p)

    options = []
    for f, ps in enumerate(s):
        if ps is None:
            options.append(change({f: ()}))
            continue
        children = {c: without(qs, f) for c, qs in enumerate(s) if qs and f in qs}
        options.append(change({**children, f: None}))
        for p in ps:
            options.append(change({f: without(ps, p)}))
            if len(s[p]) < MAX_FEATURE_PARENTS:
                options.append(change({f: without(ps, p), p: tuple(sorted((*s[p], f)))}))
        if len(ps) < MAX_FEATURE_PARENTS:
            options += [change({f: tuple(sorted((*ps, p)))}) for p, qs in enumerate(s)
                        if p != f and qs is not None and p not in ps]
    return [o for o in options if any(ps is not None for ps in o) and not _stuck_in_loop(o)]


def greedy_search(scorer, starts):
    """From each start, take the best single change until nothing helps. Returns the best end."""
    ends = []
    for current in starts:
        while True:
            best = max(single_changes(current), key=scorer.fitness)
            if scorer.fitness(best) <= scorer.fitness(current):
                break
            current = best
        ends.append(current)
    return max(ends, key=scorer.fitness)


def genetic_search(scorer, starts, seed):
    """Evolve a population of structures. The two best always survive."""
    rng = np.random.default_rng(seed)

    def mutate(s, n_changes):
        for _ in range(n_changes):
            options = single_changes(s)
            s = options[rng.integers(len(options))]
        return s

    def tournament(ranked):  # ranked best first, so the lowest position wins
        return ranked[rng.choice(len(ranked), size=3, replace=False).min()]

    population = list(starts)
    while len(population) < settings.LINK_GA_POPULATION:
        population.append(mutate(starts[rng.integers(len(starts))], rng.integers(1, 9)))
    best, stale = max(starts, key=scorer.fitness), 0
    for _ in range(settings.LINK_GA_GENERATIONS):
        ranked = sorted(population, key=scorer.fitness, reverse=True)
        if scorer.fitness(ranked[0]) > scorer.fitness(best):
            best, stale = ranked[0], 0
        else:
            stale += 1
            if stale >= settings.LINK_GA_PATIENCE:
                break
        population = list(dict.fromkeys(ranked))[:2]
        while len(population) < settings.LINK_GA_POPULATION:
            a, b = tournament(ranked), tournament(ranked)
            take_a = rng.random(len(a)) < 0.5
            child = repair_links([x if t else y for x, y, t in zip(a, b, take_a)], rng)
            population.append(mutate(child, rng.integers(0, 4)))
    return best
