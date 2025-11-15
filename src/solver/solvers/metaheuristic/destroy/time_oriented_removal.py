import random
from typing import List, Tuple
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class TimeOrientedRemoval:
    def __init__(self, problem: Problem):
        """Time-Oriented Removal operator for CVRPTW.

        Args:
            problem: Problem instance data
        """
        self.problem = problem

    def __call__(self, solution: Solution, removal_rate: float = 0.3) -> Tuple[Solution, List[int]]:
        """Remove clients based on time window characteristics.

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

        # Choose removal strategy randomly
        strategy = random.choice(['earliest', 'latest', 'tightest', 'loosest'])

        if strategy == 'earliest':
            # Remove clients with earliest time windows
            sorted_clients = sorted(all_clients,
                                  key=lambda c: self.problem.time_windows[c][0])
        elif strategy == 'latest':
            # Remove clients with latest time windows
            sorted_clients = sorted(all_clients,
                                  key=lambda c: self.problem.time_windows[c][1], reverse=True)
        elif strategy == 'tightest':
            # Remove clients with tightest time windows
            sorted_clients = sorted(all_clients,
                                  key=lambda c: self.problem.time_windows[c][1] -
                                               self.problem.time_windows[c][0])
        else:  # loosest
            # Remove clients with loosest time windows
            sorted_clients = sorted(all_clients,
                                  key=lambda c: self.problem.time_windows[c][1] -
                                               self.problem.time_windows[c][0], reverse=True)

        # Select clients with some randomization
        removed_clients = []
        for i in range(num_to_remove):
            if random.random() < 0.7:  # 70% deterministic
                removed_clients.append(sorted_clients[i])
            else:  # 30% from top candidates
                top_candidates = sorted_clients[:min(10, len(sorted_clients))]
                removed_clients.append(random.choice(top_candidates))

        # Remove selected clients from routes
        new_solution = solution.copy()
        routes_to_remove = []

        for route_id, route in new_solution.routes.items():
            new_customers = [c for c in route.customers if c not in removed_clients]
            route.customers = new_customers

            if route.is_empty():
                routes_to_remove.append(route_id)

        # Remove empty routes
        for route_id in routes_to_remove:
            new_solution.remove_route(route_id)

        return new_solution, removed_clients