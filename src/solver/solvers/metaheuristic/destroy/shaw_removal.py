import numpy as np
import random
from typing import List, Tuple, Optional
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class ShawRemoval:
    def __init__(self, problem: Problem, weights: List[float], max_neighborhood: Optional[int] = None):
        """Shaw Removal operator with enhanced diversification.

        Args:
            problem: Problem instance data
            weights: Weights for similarity calculation [distance, time, demand]
            max_neighborhood: Optional limit on neighborhood size
        """
        self.problem = problem
        self.weights = weights
        self.max_neighborhood = max_neighborhood

    def similarity(self, client1: int, client2: int) -> float:
        """Calculate similarity between two clients."""
        distance_sim = self.problem.distance_matrix[client1][client2]
        time_sim = abs(self.problem.time_windows[client1][0] - self.problem.time_windows[client2][0])
        demand_sim = abs(self.problem.demands[client1] - self.problem.demands[client2])

        return (self.weights[0] * distance_sim +
                self.weights[1] * time_sim +
                self.weights[2] * demand_sim)

    def __call__(self, solution: Solution, removal_rate: float = 0.3) -> Tuple[Solution, List[int]]:
        """Remove clients from routes based on similarity with enhanced randomization.

        Args:
            solution: Current solution
            removal_rate: Percentage of clients to remove

        Returns:
            Tuple of (partial_solution, removed_clients)
        """
        all_clients = solution.get_all_customers()

        if not all_clients:
            return solution, []

        # Dynamic removal rate
        base_removal = max(1, int(len(all_clients) * removal_rate))
        num_to_remove = max(1, int(base_removal * random.uniform(0.7, 1.3)))
        num_to_remove = min(num_to_remove, len(all_clients) - 1)

        # Enhanced seed selection strategy
        if random.random() < 0.4:  # 40% random seed
            start_client = random.choice(all_clients)
        elif random.random() < 0.7:  # 30% earliest time window
            start_client = min(all_clients, key=lambda c: self.problem.time_windows[c][0])
        else:  # 30% latest time window
            start_client = max(all_clients, key=lambda c: self.problem.time_windows[c][1])

        removed_clients = {start_client}

        # Build removal chain with enhanced selection
        while len(removed_clients) < num_to_remove:
            candidates = [c for c in all_clients if c not in removed_clients]
            if not candidates:
                break

            # Optionally limit candidate set by max_neighborhood (nearest by distance)
            if self.max_neighborhood is not None and self.max_neighborhood > 0 and len(candidates) > self.max_neighborhood:
                dist_to_removed = []
                for c in candidates:
                    min_dist = min(self.problem.distance_matrix[c][r] for r in removed_clients)
                    dist_to_removed.append((min_dist, c))
                dist_to_removed.sort(key=lambda x: x[0])
                candidates = [c for _, c in dist_to_removed[:self.max_neighborhood]]

            # Calculate similarities to removed clients
            similarities = []
            for client in candidates:
                min_similarity = min(self.similarity(client, removed) for removed in removed_clients)
                similarities.append((min_similarity, client))

            # Sort by similarity (ascending - most similar first)
            similarities.sort(key=lambda x: x[0])

            # Enhanced selection with randomization
            rnd = random.random()
            if rnd < 0.3:  # 30% random selection
                _, next_client = random.choice(similarities)
            elif rnd < 0.6:  # 30% most similar
                _, next_client = similarities[0]
            else:  # 40% from top 3 most similar
                top_candidates = similarities[:min(3, len(similarities))]
                _, next_client = random.choice(top_candidates)

            removed_clients.add(next_client)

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

        return new_solution, list(removed_clients)