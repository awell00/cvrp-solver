from ortools.sat.python import cp_model
from typing import Dict, Tuple, List
from tqdm import tqdm


class FlowConstraints:
    """Handles flow conservation constraints for CVRP."""

    @staticmethod
    def add_flow_conservation(
            model: cp_model.CpModel,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            n: int,
            K: List[int]
    ):
        """Flow conservation at each customer."""
        for k in tqdm(K, desc="Flow conservation", leave=False):
            for i in range(1, n):
                model.Add(
                    sum(X[j, i, k] for j in range(n) if j != i)
                    == sum(X[i, j, k] for j in range(n) if j != i)
                )