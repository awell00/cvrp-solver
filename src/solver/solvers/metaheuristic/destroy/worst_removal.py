import random
from typing import List, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class WorstRemoval:
    def __init__(self, problem: Problem):
        """Worst Removal operator for CVRPTW.

        Args:
            problem: Problem instance data
        """
        self.problem = problem

    def calculate_removal_cost(self, route: List[int], client_idx: int) -> float:
        """Calculate cost savings from removing a client from its current position.

        Args:
            route: Current route
            client_idx: Index of client in route

        Returns:
            Cost savings (higher = worse placement)
        """
        if len(route) <= 1:
            return 0.0

        client = route[client_idx]

        # Determine predecessor and successor
        if client_idx == 0:
            pred = 0  # depot
            succ = route[1] if len(route) > 1 else 0
        elif client_idx == len(route) - 1:
            pred = route[client_idx - 1]
            succ = 0  # depot
        else:
            pred = route[client_idx - 1]
            succ = route[client_idx + 1]

        # Calculate removal cost: cost saved by removing client
        current_cost = (self.problem.distance_matrix[pred][client] +
                       self.problem.distance_matrix[client][succ])
        direct_cost = self.problem.distance_matrix[pred][succ]

        return current_cost - direct_cost

    def __call__(self, solution: Solution, removal_rate: float = 0.3) -> Tuple[Solution, List[int]]:
        """Remove clients with highest removal costs (worst positioned).

        Args:
            solution: Current solution
            removal_rate: Percentage of clients to remove

        Returns:
            Tuple of (partial_solution, removed_clients)
        """
        all_clients = solution.get_all_customers()

        if not all_clients:
            return solution, []

        num_to_remove = max(1, int(len(all_clients) * removal_rate))
        num_to_remove = min(num_to_remove, len(all_clients) - 1)

        # Calculate removal costs for all clients
        client_costs = []
        for route_id, route in solution.routes.items():
            for idx, client in enumerate(route.customers):
                cost = self.calculate_removal_cost(route.customers, idx)
                client_costs.append((cost, client))

        # Sort by removal cost (descending - worst first)
        client_costs.sort(key=lambda x: x[0], reverse=True)

        # Select clients to remove with some randomization
        removed_clients = []
        for i in range(num_to_remove):
            if random.random() < 0.8:  # 80% deterministic worst
                _, client = client_costs[i]
            else:  # 20% from top candidates
                top_candidates = client_costs[:min(5, len(client_costs))]
                _, client = random.choice(top_candidates)
            removed_clients.append(client)

        # Remove selected clients from routes
        removed_set = set(removed_clients)
        new_solution = solution.copy()
        routes_to_remove = []

        for route_id, route in new_solution.routes.items():
            new_customers = [c for c in route.customers if c not in removed_set]
            route.customers = new_customers

            if route.is_empty():
                routes_to_remove.append(route_id)

        # Remove empty routes
        for route_id in routes_to_remove:
            new_solution.remove_route(route_id)

        return new_solution, removed_clients