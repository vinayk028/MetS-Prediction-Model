"""Shared by the tests. Importing this also puts src/ on the path."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mets.network import MISSING


def pgmpy_probabilities(network, codes):
    """P(target = 1) for each row, computed by pgmpy instead of our own code."""
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.inference import VariableElimination
    from pgmpy.models import BayesianNetwork as PgmpyNetwork

    other = PgmpyNetwork(network.edges)
    other.add_nodes_from(network.parents)
    for node, parents in network.parents.items():
        card = network.cards[node]
        table = np.moveaxis(network.tables[node], -1, 0).reshape(card, -1)
        other.add_cpds(TabularCPD(node, card, table, parents or None,
                                  [network.cards[p] for p in parents] or None))
    assert other.check_model()
    solver, result = VariableElimination(other), []
    for _, row in codes.iterrows():
        evidence = {name: int(v) for name, v in row.items() if v != MISSING}
        result.append(solver.query([network.target], evidence, show_progress=False).values[1])
    return result
