import random
from typing import List, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class RouteRemoval:
    def __init__(self, problem: Problem):
        """Route Removal operator for CVRPTW.

        Args:
            problem: Problem problem data
        """
        self.problem = problem

    def __call__(self, solution: Solution, removal_rate: float = 0.3) -> Tuple[Solution, List[int]]:
        """Remove entire routes from solution.

        Args:
            solution: Current solution
            removal_rate: Percentage of clients to remove (guides route selection)

        Returns:
            Tuple of (partial_solution, removed_clients)
        """
        if not solution.routes:
            return solution, []

        all_clients = solution.get_all_customers()
        target_removal = max(1, int(len(all_clients) * removal_rate))

        # Sort routes by different criteria
        route_info = []
        for route_id, route in solution.routes.items():
            if route.is_empty():
                continue

            route_length = len(route.customers)
            route_cost = self.calculate_route_cost(route.customers)
            avg_time_window = sum(self.problem.time_windows[c][0] for c in route.customers) / len(route.customers)

            route_info.append((route_id, route, route_length, route_cost, avg_time_window))

        if not route_info:
            return solution, []

        # Choose removal strategy
        strategy = random.choice(['shortest', 'longest', 'most_expensive', 'earliest_tw'])

        if strategy == 'shortest':
            route_info.sort(key=lambda x: x[2])
        elif strategy == 'longest':
            route_info.sort(key=lambda x: x[2], reverse=True)
        elif strategy == 'most_expensive':
            route_info.sort(key=lambda x: x[3], reverse=True)
        else:  # earliest_tw
            route_info.sort(key=lambda x: x[4])

        # Select routes to remove
        removed_clients = []
        new_solution = solution.copy()

        for route_id, route, length, cost, avg_tw in route_info:
            if len(removed_clients) >= target_removal:
                break

            # Remove this route
            removed_clients.extend(route.customers)
            new_solution.remove_route(route_id)

            if len(removed_clients) >= target_removal:
                break

        return new_solution, removed_clients

    def calculate_route_cost(self, route: List[int]) -> float:
        """Calculate total cost of a route."""
        if not route:
            return 0.0

        cost = self.problem.distance_matrix[0][route[0]]
        for i in range(len(route) - 1):
            cost += self.problem.distance_matrix[route[i]][route[i + 1]]
        cost += self.problem.distance_matrix[route[-1]][0]

        return cost