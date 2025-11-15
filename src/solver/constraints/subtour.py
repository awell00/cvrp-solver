from ortools.sat.python import cp_model
from typing import Dict, Tuple, List
from tqdm import tqdm


class SubtourConstraints:
    """Handles subtour elimination constraints using MTZ formulation."""

    @staticmethod
    def create_mtz_variables(
            model: cp_model.CpModel,
            n: int
    ) -> Dict[int, cp_model.IntVar]:
        """Create Miller-Tucker-Zemlin variables for subtour elimination."""
        return {
            i: model.NewIntVar(1, n - 1, f"U_{i}")
            for i in tqdm(range(1, n), desc="Creating MTZ vars", leave=False)
        }

    @staticmethod
    def add_subtour_elimination(
            model: cp_model.CpModel,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            n: int,
            K: List[int]
    ):
        """Miller-Tucker-Zemlin subtour elimination constraints."""
        U = SubtourConstraints.create_mtz_variables(model, n)

        for k in tqdm(K, desc="Subtour elimination", leave=False):
            for i in range(1, n):
                for j in range(1, n):
                    if i != j:
                        model.Add(
                            U[j] >= U[i] + 1 - (n - 1) * (1 - X[i, j, k])
                        )