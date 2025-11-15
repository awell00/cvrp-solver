from typing import Dict, List, Tuple, Optional
import random
from ....core.solution import Solution
from ....core.route import Route


class SolomonI1Generator:
    """Solomon I1 insertion heuristic for generating initial CVRPTW solutions."""

    def __init__(self, seed: Optional[int] = None, randomized: bool = False,
                 top_k: int = 3):
        self.seed = seed
        self.randomized = randomized
        self.top_k = top_k

        if seed is not None:
            random.seed(seed)

    def generate(self, problem) -> Solution:
        dist = problem.distance_matrix
        demands = problem.demands
        tw = (problem.time_windows if hasattr(problem, 'time_windows')
              else [])
        service = (problem.service_time if hasattr(problem, 'service_time')
                   else [0] * len(demands))
        Q = problem.capacity
        max_vehicles = problem.num_vehicles

        clients = set(range(1, len(demands)))
        routes: List[List[int]] = []

        while clients:
            seed_client = min(clients, key=lambda c: tw[c][1] if tw else 0)

            if len(routes) < max_vehicles:
                route = [seed_client]
                clients.remove(seed_client)

                while True:
                    candidates = []
                    for c in list(clients):
                        best_pos, best_cost = self._find_best_insertion(
                            route, c, dist, demands, tw, service, Q
                        )
                        if best_pos is not None:
                            candidates.append((best_cost, c, best_pos))

                    if not candidates:
                        break

                    candidates.sort(key=lambda x: x[0])

                    if self.randomized and self.top_k > 1:
                        pick_pool = candidates[:min(self.top_k,
                                                    len(candidates))]
                        _, chosen_client, chosen_pos = random.choice(pick_pool)
                    else:
                        _, chosen_client, chosen_pos = candidates[0]

                    route.insert(chosen_pos, chosen_client)
                    clients.remove(chosen_client)

                routes.append(route)
            else:
                best_choice = None
                for r_idx, route in enumerate(routes):
                    best_pos, best_cost = self._find_best_insertion(
                        route, seed_client, dist, demands, tw, service, Q
                    )
                    if best_pos is not None:
                        if (best_choice is None or
                                best_cost < best_choice[0]):
                            best_choice = (best_cost, r_idx, best_pos)

                if best_choice:
                    _, r_idx, pos = best_choice
                    routes[r_idx].insert(pos, seed_client)
                    clients.remove(seed_client)
                else:
                    clients.remove(seed_client)

        routes_dict = {}
        total_distance = 0.0

        for vehicle_id, customer_list in enumerate(routes):
            if customer_list:
                route = Route(vehicle_id, customer_list)

                route_dist = dist[0][customer_list[0]]
                for i in range(len(customer_list) - 1):
                    route_dist += dist[customer_list[i]][customer_list[i + 1]]
                route_dist += dist[customer_list[-1]][0]

                route.distance = route_dist
                total_distance += route_dist
                route.load = sum(demands[c] for c in customer_list)
                routes_dict[vehicle_id] = route

        solution = Solution(routes=routes_dict)
        solution.total_distance = total_distance
        solution.num_vehicles_used = len(routes_dict)

        return solution

    def _find_best_insertion(
        self,
        route: List[int],
        client: int,
        dist,
        demands,
        tw,
        service,
        Q: float
    ) -> Tuple[Optional[int], float]:
        best_pos = None
        best_cost = float('inf')

        for pos in range(len(route) + 1):
            if self._is_feasible_insert(route, pos, client, dist, demands,
                                        tw, service, Q):
                cost = self._insertion_cost(route, pos, client, dist)
                if cost < best_cost:
                    best_cost = cost
                    best_pos = pos

        return best_pos, best_cost

    def _is_feasible_insert(
        self,
        route: List[int],
        pos: int,
        client: int,
        dist,
        demands,
        tw,
        service,
        Q: float
    ) -> bool:
        if sum(demands[c] for c in route) + demands[client] > Q:
            return False

        new_route = route[:pos] + [client] + route[pos:]
        t = 0.0
        prev = 0

        for c in new_route:
            t += dist[prev][c]
            if tw:
                begin, end = tw[c]
                if t < begin:
                    t = begin
                if t > end:
                    return False
            t += service[c]
            prev = c

        t += dist[prev][0]
        if tw and t > tw[0][1]:
            return False

        return True

    def _insertion_cost(self, route: List[int], pos: int, client: int,
                        dist) -> float:
        if not route:
            return dist[0][client] + dist[client][0]

        prev = route[pos - 1] if pos > 0 else 0
        nxt = route[pos] if pos < len(route) else 0

        return dist[prev][client] + dist[client][nxt] - dist[prev][nxt]