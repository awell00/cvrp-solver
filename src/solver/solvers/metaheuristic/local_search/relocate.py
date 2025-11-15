from typing import Optional, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class Relocate:
    """Relocate operator with constraint validation."""

    def __init__(self, problem: Problem):
        """Initialize Relocate operator.

        Args:
            problem: Problem instance data
        """
        self.problem = problem

    def _is_feasible_route(self, route_customers: list[int]) -> bool:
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

    def find_best_relocate(self, solution: Solution) -> Optional[Tuple[int, int, int, int, float]]:
        """Find best relocate move with constraint validation."""
        best_improvement = 0.0
        best_move = None

        for route_id_from, route_from in solution.routes.items():
            if route_from.is_empty():
                continue

            for pos_from, customer in enumerate(route_from.customers):
                for route_id_to, route_to in solution.routes.items():
                    if route_id_from == route_id_to:
                        continue

                    # Pre-check capacity
                    load_to = sum(self.problem.demands[c] for c in route_to.customers)
                    if load_to + self.problem.demands[customer] > self.problem.capacity:
                        continue

                    for pos_to in range(len(route_to.customers) + 1):
                        # Create test routes
                        test_from = route_from.customers[:pos_from] + route_from.customers[pos_from + 1:]
                        test_to = route_to.customers[:pos_to] + [customer] + route_to.customers[pos_to:]

                        # Validate both routes
                        if not self._is_feasible_route(test_from) or not self._is_feasible_route(test_to):
                            continue

                        delta = self._calculate_relocate_delta(
                            route_from.customers, route_to.customers, pos_from, pos_to, customer
                        )

                        if delta < best_improvement - 1e-6:
                            best_improvement = delta
                            best_move = (route_id_from, pos_from, route_id_to, pos_to, delta)

        return best_move

    def _calculate_relocate_delta(self, route_from: list[int], route_to: list[int],
                                  pos_from: int, pos_to: int, customer: int) -> float:
        """Calculate cost change for relocate move."""
        if len(route_from) == 1:
            removal_cost = -(self.problem.distance_matrix[0][customer] + self.problem.distance_matrix[customer][0])
        else:
            prev_from = 0 if pos_from == 0 else route_from[pos_from - 1]
            next_from = 0 if pos_from == len(route_from) - 1 else route_from[pos_from + 1]

            removal_cost = (self.problem.distance_matrix[prev_from][next_from] -
                          self.problem.distance_matrix[prev_from][customer] -
                          self.problem.distance_matrix[customer][next_from])

        if not route_to:
            insertion_cost = self.problem.distance_matrix[0][customer] + self.problem.distance_matrix[customer][0]
        else:
            prev_to = 0 if pos_to == 0 else route_to[pos_to - 1]
            next_to = 0 if pos_to == len(route_to) else route_to[pos_to]

            insertion_cost = (self.problem.distance_matrix[prev_to][customer] +
                            self.problem.distance_matrix[customer][next_to] -
                            self.problem.distance_matrix[prev_to][next_to])

        return removal_cost + insertion_cost

    def __call__(self, solution: Solution, max_iterations: int = 100) -> Solution:
        """Apply relocate moves iteratively."""
        current_solution = solution.copy()

        for _ in range(max_iterations):
            move = self.find_best_relocate(current_solution)
            if move is None:
                break

            route_id_from, pos_from, route_id_to, pos_to, _ = move

            # Get the routes
            route_from = current_solution.routes[route_id_from]
            route_to = current_solution.routes[route_id_to]

            # Remove customer from source route
            customer = route_from.customers.pop(pos_from)

            # Insert customer into destination route
            route_to.insert_customer(pos_to, customer)

            # Remove empty route if needed
            if route_from.is_empty():
                current_solution.remove_route(route_id_from)

        return current_solution