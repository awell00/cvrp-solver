from typing import List, Tuple, Optional
from src.solver.core.solution import Solution


class ElitePool:
    """Maintain diverse elite solutions."""

    def __init__(self, max_size: int = 10, min_diversity: int = 5):
        self.max_size = max_size
        self.min_diversity = min_diversity
        self.solutions: List[Solution] = []

    def _hamming_distance(self, sol1: Solution, sol2: Solution) -> int:
        """Calculate Hamming distance between two solutions."""
        customers1 = set()
        customers2 = set()

        for route in sol1.routes.values():
            for customer in route.customers:
                customers1.add((customer, route.vehicle_id))

        for route in sol2.routes.values():
            for customer in route.customers:
                customers2.add((customer, route.vehicle_id))

        return len(customers1.symmetric_difference(customers2))

    def add(self, solution: Solution) -> bool:
        """Add solution if it's good enough and diverse."""
        if not self.solutions:
            self.solutions.append(solution.copy())
            return True

        # Check quality threshold
        avg_cost = sum(s.total_distance for s in self.solutions) / len(self.solutions)
        if solution.total_distance > avg_cost * 1.1:
            return False

        # Check diversity
        for i, existing in enumerate(self.solutions):
            hamming_dist = self._hamming_distance(solution, existing)

            if hamming_dist < self.min_diversity:
                if solution.total_distance < existing.total_distance:
                    self.solutions[i] = solution.copy()
                    self._sort_solutions()
                    return True
                else:
                    return False

        # Add new diverse solution
        self.solutions.append(solution.copy())
        self._sort_solutions()

        # Maintain max size
        if len(self.solutions) > self.max_size:
            self.solutions = self.solutions[:self.max_size]

        return True

    def _sort_solutions(self):
        """Sort solutions by total distance."""
        self.solutions.sort(key=lambda s: s.total_distance)

    def get_pairs(self, max_pairs: int = 5) -> List[Tuple[Solution, Solution]]:
        """Get diverse pairs for path relinking."""
        pairs = []

        for i in range(len(self.solutions)):
            for j in range(i + 1, min(i + 3, len(self.solutions))):
                pairs.append((self.solutions[i], self.solutions[j]))

                if len(pairs) >= max_pairs:
                    return pairs

        return pairs

    def get_best(self) -> Optional[Solution]:
        """Get the best solution from the pool."""
        return self.solutions[0].copy() if self.solutions else None

    def size(self) -> int:
        """Return current pool size."""
        return len(self.solutions)

    def __len__(self) -> int:
        return len(self.solutions)