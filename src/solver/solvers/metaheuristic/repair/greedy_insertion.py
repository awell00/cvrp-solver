import os
from typing import List, Tuple, Optional
from src.solver.core.solution import Solution
from src.solver.core.problem import Problem


class GreedyInsertion:
    def __init__(self, problem: Problem, mu: float = 0.5, lambda_tw: float = 1.0,
                 alpha_capacity: float = 10.0):
        """Greedy Insertion operator for CVRPTW.

        Args:
            problem: Problem instance data
            mu: Discount factor for old edges
            lambda_tw: Weight for time window penalties
            alpha_capacity: Penalty for capacity violations
        """
        self.problem = problem
        self.mu = mu
        self.lambda_tw = lambda_tw
        self.alpha_capacity = alpha_capacity

        self._insertion_cost_cache = {}

    def is_time_window_feasible(self, route_customers: List[int], client: int, insert_pos: int) -> bool:
        """Check if inserting client at position maintains time window feasibility."""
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
        cache_key = (tuple(route_customers), client, insert_pos)

        if cache_key in self._insertion_cost_cache:
            return self._insertion_cost_cache[cache_key]

        if not route_customers:
            cost = (self.problem.distance_matrix[0][client] +
                    self.problem.distance_matrix[client][0])
        else:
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
            dist_cost = new_cost - self.mu * old_cost

            client_tw = self.problem.time_windows[client]
            tw_urgency = self.lambda_tw * (1.0 / (client_tw[1] - client_tw[0] + 1.0))
            cost = dist_cost + tw_urgency

        self._insertion_cost_cache[cache_key] = cost
        return cost

    def find_best_insertion(self, solution: Solution, client: int) -> Optional[Tuple[int, int, float]]:
        """Find best feasible insertion position for a client."""
        best_route = None
        best_pos = None
        min_cost = float('inf')

        for route_id, route in solution.routes.items():
            current_load = sum(self.problem.demands[c] for c in route.customers)
            if current_load + self.problem.demands[client] > self.problem.capacity:
                continue

            for pos in range(len(route.customers) + 1):
                if not self.is_time_window_feasible(route.customers, client, pos):
                    continue

                cost = self.insertion_cost(route.customers, client, pos)
                if cost < min_cost:
                    min_cost = cost
                    best_route = route_id
                    best_pos = pos

        if best_route is not None:
            return (best_route, best_pos, min_cost)

        return None

    # In greedy_insertion.py
    def _insert_client(self, solution: Solution, client: int) -> None:
        """Insert a client into the best position or create a new route.

        Args:
            solution: Solution to insert client into
            client: Client ID to insert
        """
        insertion = self.find_best_insertion(solution, client)

        if insertion is not None:
            route_id, pos, _ = insertion
            route = solution.routes[route_id]
            route.insert_customer(pos, client)
        else:
            new_route_id = max(solution.routes.keys(), default=-1) + 1
            from src.solver.core.route import Route
            new_route = Route(new_route_id, [client])
            solution.add_route(new_route)

    def _sort_clients_by_time_window(self, clients: List[int]) -> List[int]:
        """Sort clients by their time window start time.

        Args:
            clients: List of client IDs to sort

        Returns:
            Sorted list of client IDs
        """
        return sorted(clients, key=lambda c: self.problem.time_windows[c][0])

    def __call__(self, solution: Solution, removed_clients: List[int]) -> Solution:
        new_solution = solution.copy()
        sorted_clients = self._sort_clients_by_time_window(removed_clients)

        for client in sorted_clients:
            self._insert_client(new_solution, client)

        return new_solution


class ParallelGreedyInsertion(GreedyInsertion):
    def __init__(self, problem: Problem, num_processes: int = None, **kwargs):
        super().__init__(problem, **kwargs)
        self.num_processes = num_processes or os.cpu_count()

    def find_best_insertion_parallel(self, solution: Solution, client: int) -> Optional[Tuple[int, int, float]]:
        """Find best insertion using parallel evaluation."""

        def evaluate_route_insertions(args):
            route_id, route_customers, client, problem = args
            best_pos, best_cost = None, float('inf')

            current_load = sum(problem.demands[c] for c in route_customers)
            if current_load + problem.demands[client] > problem.capacity:
                return None

            for pos in range(len(route_customers) + 1):
                if not self.is_time_window_feasible(route_customers, client, pos):
                    continue

                cost = self.insertion_cost(route_customers, client, pos)
                if cost < best_cost:
                    best_cost = cost
                    best_pos = pos

            return (route_id, best_pos, best_cost) if best_pos is not None else None

        tasks = [(route_id, route.customers, client, self.problem)
                for route_id, route in solution.routes.items()]

        if not tasks:
            return None

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=self.num_processes) as executor:
            results = list(executor.map(evaluate_route_insertions, tasks))

        valid_results = [r for r in results if r is not None]
        if not valid_results:
            return None

        return min(valid_results, key=lambda x: x[2])

    def __call__(self, solution: Solution, removed_clients: List[int]) -> Solution:
        """Reinsert with parallel evaluation."""
        new_solution = solution.copy()
        sorted_clients = self._sort_clients_by_time_window(removed_clients)

        for client in sorted_clients:
            # Use parallel insertion finding
            insertion = self.find_best_insertion_parallel(new_solution, client)

            if insertion is not None:
                route_id, pos, _ = insertion
                route = new_solution.routes[route_id]
                route.insert_customer(pos, client)
            else:
                new_route_id = max(new_solution.routes.keys(), default=-1) + 1
                from src.solver.core.route import Route
                new_route = Route(new_route_id, [client])
                new_solution.add_route(new_route)

        return new_solution
