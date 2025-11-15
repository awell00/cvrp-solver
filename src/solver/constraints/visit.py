from ortools.sat.python import cp_model
from typing import Dict, Tuple, List
from tqdm import tqdm


class VisitConstraints:
    """Handles visit-once constraints for CVRP."""

    @staticmethod
    def add_visit_once(
            model: cp_model.CpModel,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            n: int,
            K: List[int]
    ):
        """Each customer visited exactly once."""
        for i in tqdm(range(1, n), desc="Visit-once constraints", leave=False):
            model.Add(
                sum(X[j, i, k] for j in range(n) for k in K if j != i) == 1
            )