import random
from typing import List, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class RandomRemoval:
    def __init__(self, problem: Problem):
        """Random Removal operator for CVRPTW.

        Args:
            problem: Problem data
        """
        self.problem = problem

    def __call__(self, solution: Solution, removal_rate: float = 0.3) -> Tuple[Solution, List[int]]:
        """Remove clients randomly from routes.

        Args:
            solution: Current solution (Solution object)
            removal_rate: Percentage of clients to remove

        Returns:
            Tuple of (partial_solution, removed_clients)
        """
        all_clients = solution.get_all_customers()

        if not all_clients:
            return solution, []

        # Calculate number of clients to remove
        num_to_remove = max(1, int(len(all_clients) * removal_rate))
        num_to_remove = min(num_to_remove, len(all_clients) - 1)

        # Randomly select clients to remove
        removed_clients = random.sample(all_clients, num_to_remove)
        removed_set = set(removed_clients)

        # Create new solution with clients removed
        new_solution = solution.copy()
        routes_to_remove = []

        for route_id, route in new_solution.routes.items():
            # Filter out removed clients
            new_customers = [c for c in route.customers if c not in removed_set]
            route.customers = new_customers
            
            # Mark empty routes for removal
            if route.is_empty():
                routes_to_remove.append(route_id)

        # Remove empty routes
        for route_id in routes_to_remove:
            new_solution.remove_route(route_id)

        return new_solution, removed_clients