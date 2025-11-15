from typing import List, Optional, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem
from src.solver.core.route import Route
import random


class PathRelinking:
    """Path relinking between elite solutions with constraint validation."""

    def __init__(self, problem: Problem, max_steps: int = 20):
        """Initialize PathRelinking operator.

        Args:
            problem: Problem instance
            max_steps: Maximum number of relinking steps
        """
        self.problem = problem
        self.max_steps = max_steps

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

            service_time = self.problem.service_time[customer] if self.problem.service_time else 0
            current_time = max(current_time, tw_start) + service_time
            prev = customer

        return_time = current_time + self.problem.distance_matrix[prev][0]
        depot_tw_end = self.problem.time_windows[0][1]
        return return_time <= depot_tw_end

    def _calculate_solution_cost(self, solution: Solution) -> float:
        """Calculate total distance of solution."""
        total_distance = 0.0

        for route in solution.routes.values():
            if not route.customers:
                continue

            total_distance += self.problem.distance_matrix[0][route.customers[0]]

            for i in range(len(route.customers) - 1):
                total_distance += self.problem.distance_matrix[route.customers[i]][route.customers[i + 1]]

            total_distance += self.problem.distance_matrix[route.customers[-1]][0]

        return total_distance

    def _get_move_candidates(self, current: Solution, target: Solution) -> List[Tuple]:
        """Identify possible moves to transform current towards target."""
        moves = []

        # Build target assignment mapping
        target_assignment = {}
        for vid, route in target.routes.items():
            for pos, customer in enumerate(route.customers):
                target_assignment[customer] = (vid, pos)

        # Find customers in wrong routes
        for from_vid, from_route in current.routes.items():
            for from_pos, customer in enumerate(from_route.customers):
                target_vid, target_pos = target_assignment.get(customer, (None, None))

                if target_vid and (target_vid != from_vid or target_pos != from_pos):
                    moves.append(('relocate', customer, from_vid, from_pos, target_vid, target_pos))

        return moves

    def relink(self, start: Solution, end: Solution, validate_func) -> Optional[Solution]:
        """Perform path relinking from start to end solution.

        Args:
            start: Starting solution
            end: Target solution
            validate_func: Function to validate solution constraints

        Returns:
            Best solution found during relinking, or None if no improvement
        """
        current = start.copy()
        best_solution = start.copy()
        best_cost = self._calculate_solution_cost(start)

        for step in range(self.max_steps):
            moves = self._get_move_candidates(current, end)

            if not moves:
                break

            best_move = None
            best_move_cost = float('inf')

            for move in random.sample(moves, min(10, len(moves))):
                test_solution = self._apply_move(current, move)

                if test_solution and validate_func(test_solution):
                    test_cost = self._calculate_solution_cost(test_solution)
                    if test_cost < best_move_cost:
                        best_move_cost = test_cost
                        best_move = (test_cost, test_solution)

            if best_move:
                _, current = best_move

                if best_move_cost < best_cost:
                    best_cost = best_move_cost
                    best_solution = current.copy()
            else:
                break

        return best_solution if best_cost < self._calculate_solution_cost(start) else None

    def _apply_move(self, solution: Solution, move: Tuple) -> Optional[Solution]:
        """Apply a relocation move to solution."""
        move_type, customer, from_vid, from_pos, to_vid, to_pos = move

        if move_type != 'relocate':
            return None

        new_solution = solution.copy()

        # Remove customer from source route
        if from_vid in new_solution.routes:
            from_route = new_solution.routes[from_vid]
            if customer in from_route.customers:
                from_route.customers.remove(customer)

                # Remove empty route
                if not from_route.customers:
                    del new_solution.routes[from_vid]

        # Insert customer into target route
        if to_vid not in new_solution.routes:
            new_solution.routes[to_vid] = Route(to_vid, [])

        to_route = new_solution.routes[to_vid]
        insert_pos = min(to_pos, len(to_route.customers))
        to_route.customers.insert(insert_pos, customer)

        # Validate routes
        if from_vid in new_solution.routes:
            if not self._is_feasible_route(new_solution.routes[from_vid].customers):
                return None

        if not self._is_feasible_route(to_route.customers):
            return None

        # Update solution metrics
        new_solution.total_distance = self._calculate_solution_cost(new_solution)
        new_solution.num_vehicles_used = len([r for r in new_solution.routes.values() if r.customers])

        return new_solution