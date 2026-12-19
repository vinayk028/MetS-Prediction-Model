"""Discrete Bayesian network: learn probabilities and predict.

All values are integer range codes; -1 means missing. The links are a plain
{node: [parents]} dict, so any search method can produce them.
"""
import numpy as np

from . import config as cfg

MISSING = -1


def conditional_table(values, shape, smoothing=cfg.SMOOTHING):
    """P(last column | other columns) from rows of codes.

    Smoothing means no combination ever has zero probability, so every patient
    gets a prediction even if their combination was never seen in training.
    """
    counts = np.zeros(shape)
    np.add.at(counts, tuple(values.T), 1)
    counts += smoothing / counts.size
    return counts / counts.sum(axis=-1, keepdims=True)


class BayesianNetwork:
    def __init__(self, target, cards, parents, tables=None):
        """cards: {node: number of ranges}; tables: {node: P(node | parents), node last}."""
        self.target, self.cards, self.parents = target, cards, parents
        self.tables = tables or {}

    @property
    def edges(self):
        return [(p, node) for node, ps in self.parents.items() for p in ps]

    def fit(self, codes):
        """Estimate every table, using all rows where that node and its parents are known."""
        for node, parents in self.parents.items():
            family = [*parents, node]
            values = codes[family].to_numpy()
            values = values[(values != MISSING).all(axis=1)]
            self.tables[node] = conditional_table(values, [self.cards[n] for n in family])
        return self

    def predict_proba(self, codes):
        """Exact P(target = 1 | known values) for each row; missing values are summed out."""
        features = [n for n in self.parents if n != self.target]
        values = codes[features].to_numpy()
        result = np.empty(len(codes))
        # Rows missing the same features share one calculation, done as a single batch.
        patterns, group = np.unique(values == MISSING, axis=0, return_inverse=True)
        for i, missing in enumerate(patterns):
            rows = np.flatnonzero(group.ravel() == i)
            known = {f: values[rows, j] for j, f in enumerate(features) if not missing[j]}
            result[rows] = self._posterior(known, len(rows))
        return result

    def _posterior(self, known, n_rows):
        axis = {node: i + 1 for i, node in enumerate(self.parents)}  # 0 is the row axis
        operands = [np.ones(n_rows), [0]]
        for node, table in self.tables.items():
            family = [*self.parents[node], node]
            fixed = [i for i, n in enumerate(family) if n in known]
            free = [i for i, n in enumerate(family) if n not in known]
            if not free:
                continue  # constant for every target value
            table = table.transpose(fixed + free)
            if fixed:
                table = table[tuple(known[family[i]] for i in fixed)]
            operands += [table, [0] * bool(fixed) + [axis[family[i]] for i in free]]
        joint = np.einsum(*operands, [0, axis[self.target]], optimize="greedy")
        return joint[:, 1] / joint.sum(axis=1)

    def to_dict(self):
        return {"target": self.target, "cards": self.cards, "parents": self.parents,
                "tables": {n: t.tolist() for n, t in self.tables.items()}}

    @classmethod
    def from_dict(cls, d):
        return cls(d["target"], d["cards"], d["parents"],
                   {n: np.array(t) for n, t in d["tables"].items()})
