from typing import List, Tuple, Optional
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class RegretKInsertion:
    def __init__(self, problem: Problem, k: int = 2, lambda_tw: float = 1.0,
                 alpha_capacity: float = 10.0):
        """Regret-k Insertion operator for CVRPTW.

        Args:
            problem: Problem instance data
            k: Number of best positions to consider for regret calculation
            lambda_tw: Weight for time window penalties
            alpha_capacity: Penalty for capacity violations
        """
        self.problem = problem
        self.k = k
        self.lambda_tw = lambda_tw
        self.alpha_capacity = alpha_capacity

    def is_time_window_feasible(self, route_customers: List[int], client: int, insert_pos: int) -> bool:
        """Check if inserting client maintains time window feasibility."""
        new_route = route_customers[:insert_pos] + [client] + route_customers[insert_pos:]

        current_time = 0.0
        prev_node = 0

        for customer in new_route:
            travel_time = self.problem.distance_matrix[prev_node][customer]
            arrival_time = current_time + travel_time

            tw_start, tw_end = self.problem.time_windows[customer]

            if arrival_time > tw_end:
                return False

            service_start = max(arrival_time, tw_start)
            current_time = service_start + self.problem.service_time[customer]
            prev_node = customer

        return_travel = self.problem.distance_matrix[prev_node][0]
        depot_arrival = current_time + return_travel
        depot_tw_end = self.problem.time_windows[0][1]

        return depot_arrival <= depot_tw_end

    def insertion_cost(self, route_customers: List[int], client: int, insert_pos: int) -> float:
        """Calculate insertion cost for a client at a specific position."""
        if not route_customers:
            return (self.problem.distance_matrix[0][client] +
                    self.problem.distance_matrix[client][0])

        if insert_pos == 0:
            prev_client = 0
            next_client = route_customers[0]
        elif insert_pos == len(route_customers):
            prev_client = route_customers[-1]
            next_client = 0
        else:
            prev_client = route_customers[insert_pos - 1]
            next_client = route_customers[insert_pos]

        old_cost = self.problem.distance_matrix[prev_client][next_client]
        new_cost = (self.problem.distance_matrix[prev_client][client] +
                    self.problem.distance_matrix[client][next_client])

        return new_cost - old_cost

    def find_k_best_insertions(self, solution: Solution, client: int) -> List[Tuple[float, int, int]]:
        """Find k best insertion positions for a client."""
        insertions = []

        for route_id, route in solution.routes.items():
            current_load = sum(self.problem.demands[c] for c in route.customers)
            if current_load + self.problem.demands[client] > self.problem.capacity:
                continue

            for pos in range(len(route.customers) + 1):
                if not self.is_time_window_feasible(route.customers, client, pos):
                    continue

                cost = self.insertion_cost(route.customers, client, pos)
                insertions.append((cost, route_id, pos))

        insertions.sort(key=lambda x: x[0])
        return insertions[:self.k]

    def calculate_regret(self, insertions: List[Tuple[float, int, int]]) -> float:
        """Calculate regret-k value for a client."""
        if len(insertions) < 2:
            return float('inf')

        regret = sum(insertions[i][0] - insertions[0][0] for i in range(1, min(self.k, len(insertions))))
        return regret

    def __call__(self, solution: Solution, removed_clients: List[int]) -> Solution:
        """Reinsert removed clients using regret-k insertion."""
        new_solution = solution.copy()

        already_inserted = set()
        for route in new_solution.routes.values():
            already_inserted.update(route.customers)

        uninserted_clients = [c for c in removed_clients if c not in already_inserted]

        while uninserted_clients:
            client_regrets = []
            for client in uninserted_clients:
                insertions = self.find_k_best_insertions(new_solution, client)
                if insertions:
                    regret = self.calculate_regret(insertions)
                    client_regrets.append((regret, client, insertions[0]))
                else:
                    client_regrets.append((float('inf'), client, None))

            if not client_regrets:
                break

            client_regrets.sort(key=lambda x: x[0], reverse=True)

            regret, client, best_insertion = client_regrets[0]

            if best_insertion is not None:
                cost, route_id, pos = best_insertion
                route = new_solution.routes[route_id]
                route.insert_customer(pos, client)
            else:
                new_route_id = max(new_solution.routes.keys(), default=-1) + 1
                from src.solver.core.route import Route
                new_route = Route(new_route_id, [client])
                new_solution.add_route(new_route)

            uninserted_clients.remove(client)
            already_inserted.add(client)

        return new_solution