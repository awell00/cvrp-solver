from typing import Dict, List, Optional, Tuple
import math
from ....core.solution import Solution
from ....core.route import Route


class SweepGenerator:
    """Sweep insertion heuristic for generating initial CVRPTW solutions."""

    def __init__(self):
        pass

    def generate(self, problem) -> Solution:
        coords = [customer.coordinates for customer in problem.customers]
        dist = problem.distance_matrix
        demands = problem.demands
        tw = (problem.time_windows if hasattr(problem, 'time_windows')
              else [])
        service = (problem.service_time if hasattr(problem, 'service_time')
                   else [0] * len(demands))
        Q = problem.capacity
        max_vehicles = problem.num_vehicles

        depot = coords[0]
        clients = list(range(1, len(coords)))

        angles = [
            (i, math.atan2(coords[i][1] - depot[1], coords[i][0] - depot[0]))
            for i in clients
        ]
        sorted_clients = [i for i, _ in sorted(angles, key=lambda x: x[1])]

        routes: List[List[int]] = []

        for client in sorted_clients:
            inserted = False
            best_route, best_pos, best_violation = None, None, float('inf')

            for r, route in enumerate(routes):
                for pos in range(len(route) + 1):
                    feasible, violation = self._check_insertion(
                        route, pos, client, dist, demands, tw, service, Q
                    )
                    if feasible:
                        routes[r].insert(pos, client)
                        inserted = True
                        break
                    elif violation < best_violation:
                        best_violation = violation
                        best_route, best_pos = r, pos
                if inserted:
                    break

            if not inserted:
                if len(routes) < max_vehicles:
                    routes.append([client])
                else:
                    if best_route is not None:
                        routes[best_route].insert(best_pos, client)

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

    def _check_insertion(
        self,
        route: List[int],
        pos: int,
        client: int,
        dist,
        demands,
        tw,
        service,
        Q: float
    ) -> Tuple[bool, float]:
        new_route = route[:pos] + [client] + route[pos:]

        load = sum(demands[c] for c in new_route)
        if load > Q:
            return False, float('inf')

        t = 0.0
        prev = 0
        violation = 0.0

        for c in new_route:
            t += dist[prev][c]
            if tw:
                begin, end = tw[c]
                if t < begin:
                    t = begin
                elif t > end:
                    violation += t - end
            t += service[c]
            prev = c

        t += dist[prev][0]
        if tw and t > tw[0][1]:
            violation += t - tw[0][1]

        return violation == 0, violation