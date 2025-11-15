from typing import List, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class TwoOpt:
    """2-opt local search with constraint validation."""

    def __init__(self, problem: Problem):
        """Initialize TwoOpt operator.

        Args:
            problem: Problem instance data
        """
        self.problem = problem

    def _is_feasible_route(self, route_customers: List[int]) -> bool:
        """Check if route satisfies capacity and time window constraints."""
        if not route_customers:
            return True

        # Capacity check
        total_demand = sum(self.problem.demands[c] for c in route_customers)
        if total_demand > self.problem.capacity:
            return False

        # Time window check
        if not self.problem.time_windows:
            return True

        current_time = 0.0
        prev = 0

        for customer in route_customers:
            current_time += self.problem.distance_matrix[prev][customer]
            tw_start, tw_end = self.problem.time_windows[customer]

            if current_time > tw_end:
                return False

            current_time = max(current_time, tw_start) + self.problem.service_time[customer]
            prev = customer

        return_time = current_time + self.problem.distance_matrix[prev][0]
        depot_tw_end = self.problem.time_windows[0][1]
        return return_time <= depot_tw_end

    def improve_route(self, route_customers: List[int]) -> Tuple[List[int], float]:
        """Apply 2-opt to a single route with constraint validation."""
        if len(route_customers) <= 2:
            return route_customers, 0.0

        improved = True
        improvement = 0.0
        current_route = route_customers.copy()

        while improved:
            improved = False
            best_delta = 0.0
            best_i, best_j = -1, -1

            for i in range(len(current_route) - 1):
                for j in range(i + 2, len(current_route)):
                    # Calculate improvement
                    prev_i = 0 if i == 0 else current_route[i - 1]
                    next_j = 0 if j == len(current_route) - 1 else current_route[j + 1]

                    old_cost = (self.problem.distance_matrix[prev_i][current_route[i]] +
                               self.problem.distance_matrix[current_route[j]][next_j])
                    new_cost = (self.problem.distance_matrix[prev_i][current_route[j]] +
                               self.problem.distance_matrix[current_route[i]][next_j])

                    delta = old_cost - new_cost

                    if delta > best_delta:
                        # Test feasibility before accepting
                        test_route = current_route.copy()
                        test_route[i:j + 1] = list(reversed(test_route[i:j + 1]))

                        if self._is_feasible_route(test_route):
                            best_delta = delta
                            best_i, best_j = i, j

            if best_delta > 1e-6:
                # Apply best 2-opt move
                current_route[best_i:best_j + 1] = list(reversed(current_route[best_i:best_j + 1]))
                improvement += best_delta
                improved = True

        return current_route, improvement

    def __call__(self, solution: Solution) -> Solution:
        """Apply 2-opt to all routes."""
        improved_solution = solution.copy()

        for route_id, route in improved_solution.routes.items():
            if route.is_empty():
                continue

            improved_customers, _ = self.improve_route(route.customers)
            route.customers = improved_customers

        return improved_solution