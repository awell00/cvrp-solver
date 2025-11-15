from typing import List, Optional, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class Exchange:
    """Exchange operator with constraint validation."""

    def __init__(self, problem: Problem):
        """Initialize Exchange operator.

        Args:
            problem: Problem instance data
        """
        self.problem = problem

    def _is_feasible_route(self, route: List[int]) -> bool:
        """Check if route satisfies capacity and time window constraints."""
        if not route:
            return True

        # Capacity check
        total_demand = sum(self.problem.demands[c] for c in route)
        if total_demand > self.problem.capacity:
            return False

        # Time window check
        if not self.problem.time_windows:
            return True

        current_time = 0.0
        prev = 0

        for customer in route:
            current_time += self.problem.distance_matrix[prev][customer]
            tw_start, tw_end = self.problem.time_windows[customer]

            if current_time > tw_end:
                return False

            current_time = max(current_time, tw_start) + self.problem.service_time[customer]
            prev = customer

        return_time = current_time + self.problem.distance_matrix[prev][0]
        depot_tw_end = self.problem.time_windows[0][1]
        return return_time <= depot_tw_end

    def find_best_exchange(self, solution: Solution) -> Optional[Tuple]:
        """Find best exchange move with constraint validation."""
        best_improvement = 0.0
        best_move = None

        routes = list(solution.routes.items())

        for i, (route_id_1, route_1) in enumerate(routes):
            for j, (route_id_2, route_2) in enumerate(routes[i + 1:], i + 1):
                # 1-1 exchange
                for pos_1, cust_1 in enumerate(route_1.customers):
                    for pos_2, cust_2 in enumerate(route_2.customers):
                        # Create test routes
                        test_route_1 = route_1.customers.copy()
                        test_route_2 = route_2.customers.copy()
                        test_route_1[pos_1] = cust_2
                        test_route_2[pos_2] = cust_1

                        # Validate both routes
                        if not self._is_feasible_route(test_route_1) or not self._is_feasible_route(test_route_2):
                            continue

                        delta = self._calculate_exchange_delta(
                            route_1.customers, route_2.customers, [pos_1], [pos_2]
                        )
                        if delta < best_improvement - 1e-6:
                            best_improvement = delta
                            best_move = (route_id_1, [pos_1], route_id_2, [pos_2], '1-1')

        return best_move

    def _calculate_exchange_delta(self, route_1: List[int], route_2: List[int],
                                  positions_1: List[int], positions_2: List[int]) -> float:
        """Calculate cost change for exchange."""
        delta = 0.0

        for pos in positions_1:
            customer = route_1[pos]
            prev = 0 if pos == 0 else route_1[pos - 1]
            next_c = 0 if pos == len(route_1) - 1 else route_1[pos + 1]
            delta -= (self.problem.distance_matrix[prev][customer] +
                     self.problem.distance_matrix[customer][next_c])
            delta += self.problem.distance_matrix[prev][next_c]

        for pos in positions_2:
            customer = route_2[pos]
            prev = 0 if pos == 0 else route_2[pos - 1]
            next_c = 0 if pos == len(route_2) - 1 else route_2[pos + 1]
            delta -= (self.problem.distance_matrix[prev][customer] +
                     self.problem.distance_matrix[customer][next_c])
            delta += self.problem.distance_matrix[prev][next_c]

        return delta

    def __call__(self, solution: Solution, max_iterations: int = 50) -> Solution:
        """Apply exchange moves iteratively."""
        current_solution = solution.copy()

        for _ in range(max_iterations):
            move = self.find_best_exchange(current_solution)
            if move is None:
                break

            route_id_1, positions_1, route_id_2, positions_2, move_type = move

            # Perform the swap correctly
            for p1, p2 in zip(positions_1, positions_2):
                route_1 = current_solution.routes[route_id_1]
                route_2 = current_solution.routes[route_id_2]
                route_1.customers[p1], route_2.customers[p2] = \
                    route_2.customers[p2], route_1.customers[p1]

        return current_solution