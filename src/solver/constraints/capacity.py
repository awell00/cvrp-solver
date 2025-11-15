from ortools.sat.python import cp_model
from typing import Dict, Tuple, List, Union
import numpy as np
from tqdm import tqdm


class CapacityConstraints:
    """Handles capacity constraints for CVRP."""

    @staticmethod
    def add_capacity_constraints(
            model: cp_model.CpModel,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            demands: Union[np.ndarray, List[float]],
            capacity: float,
            n: int,
            K: List[int]
    ):
        """Capacity constraint per vehicle."""
        for k in tqdm(K, desc="Capacity constraints", leave=False):
            model.Add(
                sum(
                    demands[i] * X[i, j, k]
                    for i in range(1, n)
                    for j in range(n)
                    if i != j
                ) <= capacity
            )