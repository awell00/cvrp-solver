from ortools.sat.python import cp_model
from typing import Dict, Tuple, List
from tqdm import tqdm


class DepotConstraints:
    """Handles depot-related constraints for CVRP."""

    @staticmethod
    def add_depot_constraints(
            model: cp_model.CpModel,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            n: int,
            K: List[int]
    ):
        """Vehicle depot constraints (leave/return)."""
        for k in tqdm(K, desc="Depot constraints", leave=False):
            # Vehicle leaves depot at most once
            model.Add(sum(X[0, j, k] for j in range(1, n)) <= 1)
            # If vehicle leaves, it must return
            model.Add(
                sum(X[0, j, k] for j in range(1, n))
                == sum(X[i, 0, k] for i in range(1, n))
            )