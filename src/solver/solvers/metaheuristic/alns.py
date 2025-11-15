import os
import random
import time
import multiprocessing as mp
from typing import Any, List, Optional, Tuple, Set
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from tqdm import tqdm

from src.evaluation.gap_calculator import GapCalculator
from ...core.problem import Problem
from ...core.solution import Solution
from ...constraints.capacity import CapacityConstraints
from ...constraints.depot import DepotConstraints
from ...constraints.flow import FlowConstraints
from ...constraints.subtour import SubtourConstraints
from ...constraints.time_window import TimeWindowConstraints
from ...constraints.visit import VisitConstraints
from ...io.write import SolutionWriter
from .acceptance.sa import SimulatedAnnealingAcceptance
from .destroy.random_removal import RandomRemoval
from .destroy.route_removal import RouteRemoval
from .destroy.shaw_removal import ShawRemoval
from .destroy.time_oriented_removal import TimeOrientedRemoval
from .destroy.worst_removal import WorstRemoval
from .repair.greedy_insertion import GreedyInsertion, ParallelGreedyInsertion
from .repair.noisy_regret_2_insertion import NoisyRegret2Insertion
from .repair.regret_k_insertion import RegretKInsertion


class ALNS:
    """Adaptive Large Neighborhood Search solver for Vehicle Routing Problem."""

    SCORE_NEW_BEST = 5
    SCORE_BETTER = 3
    SCORE_ACCEPTED = 1
    SCORE_REJECTED = 0
    CACHE_SIZE_LIMIT = 10000

    def __init__(
            self,
            problem: Problem,
            max_iterations: int = 1000,
            segment_size: int = 100,
            decay_factor: float = 0.05,
            instance_name: str = "instance",
            run_number: int = 1,
            save_iterations: bool = True,
            seed: Optional[int] = None,
            target_gap: Optional[float] = None,
            verbose: bool = True,
    ):
        self.problem = problem
        self.max_iterations = max_iterations
        self.segment_size = segment_size
        self.decay_factor = decay_factor
        self.instance_name = instance_name
        self.run_number = run_number
        self.save_iterations = save_iterations
        self.seed = seed
        self.improvement_count = 0
        self.target_gap = target_gap
        self.verbose = verbose

        self._init_caches()
        self._init_random_seeds()
        self._init_gap_calculator()
        self._init_constraints()
        self._init_operators()
        self._init_operator_weights()
        self._init_acceptance_criterion()
        self._setup_save_directory()

    def _print(self, *args, **kwargs):
        if self.verbose:
            print(*args, **kwargs)

    def _init_caches(self) -> None:
        self._distance_cache = {}
        self._tw_feasibility_cache = {}
        self._capacity_feasibility_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0

    def _init_random_seeds(self) -> None:
        if self.seed is not None:
            random.seed(self.seed)
            np.random.seed(self.seed)

    def _init_gap_calculator(self) -> None:
        self.gap_calculator = (
            GapCalculator(solve_method="alns")
            if self.target_gap is not None
            else None
        )

    def _setup_save_directory(self) -> None:
        if not self.save_iterations:
            return

        current_file = os.path.abspath(__file__)
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(current_file)))))

        while True:
            run_folder = f"{self.instance_name}_RUN_{self.run_number}"
            folder_path = os.path.join(base_dir, "data", "solutions", "alns", run_folder)
            if not os.path.exists(folder_path):
                os.makedirs(folder_path, exist_ok=True)
                break
            self.run_number += 1

        self.run_folder = run_folder
        self.solution_writer = SolutionWriter(type=f"alns/{run_folder}", verbose=self.verbose)

    def _init_constraints(self) -> None:
        self.time_window_constraints = TimeWindowConstraints()
        self.capacity_constraints = CapacityConstraints()
        self.depot_constraints = DepotConstraints()
        self.flow_constraints = FlowConstraints()
        self.subtour_constraints = SubtourConstraints()
        self.visit_constraints = VisitConstraints()

    def _init_operators(self) -> None:
        self.destroy_operators = [
            ShawRemoval(self.problem, weights=[1.0, 0.1, 0.1]),
            RandomRemoval(self.problem),
            WorstRemoval(self.problem),
            TimeOrientedRemoval(self.problem),
            RouteRemoval(self.problem),
        ]

        insertion_class = (
            ParallelGreedyInsertion if self.problem.num_customers >= 100
            else GreedyInsertion
        )

        self.repair_operators = [
            insertion_class(
                self.problem,
                num_processes=mp.cpu_count() if self.problem.num_customers >= 100 else None
            ),
            RegretKInsertion(self.problem, k=2),
            NoisyRegret2Insertion(self.problem, noise_factor=0.1),
        ]

    def _init_operator_weights(self) -> None:
        num_destroy = len(self.destroy_operators)
        num_repair = len(self.repair_operators)

        self.destroy_weights = [1.0] * num_destroy
        self.repair_weights = [1.0] * num_repair
        self.destroy_scores = [0.0] * num_destroy
        self.repair_scores = [0.0] * num_repair
        self.destroy_usage = [0] * num_destroy
        self.repair_usage = [0] * num_repair

    def _init_acceptance_criterion(self) -> None:
        self.acceptance = SimulatedAnnealingAcceptance(
            initial_temperature=100.0,
            cooling_rate=0.99,
            min_temperature=0.01
        )

    def _save_solution_iteration(self, solution: Solution, iteration: int) -> None:
        if not self.save_iterations:
            return

        filename = (
            f"{self.instance_name}_{self.run_folder}_ITER_{iteration}_"
            f"IMPROVEMENT_{self.improvement_count}"
        )

        try:
            rounded_cost = round(solution.total_distance, 1)
            self.solution_writer.write_solution(
                solution=solution, cost=rounded_cost, name=filename
            )
            self.improvement_count += 1
        except Exception as e:
            self._print(f"Warning: Failed to save solution at iteration {iteration}: {e}")

    def _calculate_route_distance(self, customers: List[int]) -> float:
        if not customers:
            return 0.0

        route_key = tuple(customers)
        if route_key in self._distance_cache:
            self._cache_hits += 1
            return self._distance_cache[route_key]

        self._cache_misses += 1
        distance = self.problem.distance_matrix[0][customers[0]]

        for i in range(len(customers) - 1):
            distance += self.problem.distance_matrix[customers[i]][customers[i + 1]]

        distance += self.problem.distance_matrix[customers[-1]][0]
        self._distance_cache[route_key] = distance

        return distance

    def _calculate_solution_distance(self, solution: Solution) -> float:
        total_distance = 0.0
        vehicles_used = 0

        for route in solution.routes.values():
            if route.customers:
                total_distance += self._calculate_route_distance(route.customers)
                vehicles_used += 1

        solution.num_vehicles_used = vehicles_used
        return total_distance

    def _has_valid_data(self, data: Any) -> bool:
        if data is None:
            return False
        if isinstance(data, np.ndarray) and data.size == 0:
            return False
        if hasattr(data, "__len__") and len(data) == 0:
            return False
        return True

    def _validate_route_capacity(self, customers: List[int]) -> bool:
        if not customers or not self._has_valid_data(self.problem.demands):
            return True

        route_key = tuple(sorted(customers))
        if route_key in self._capacity_feasibility_cache:
            self._cache_hits += 1
            return self._capacity_feasibility_cache[route_key]

        self._cache_misses += 1
        total_demand = sum(self.problem.demands[c] for c in customers)
        result = total_demand <= self.problem.capacity

        self._capacity_feasibility_cache[route_key] = result
        return result

    def _validate_route_time_windows(self, customers: List[int]) -> bool:
        if not customers or not self._has_valid_data(self.problem.time_windows):
            return True

        route_key = tuple(customers)
        if route_key in self._tw_feasibility_cache:
            return self._tw_feasibility_cache[route_key]

        current_time = 0.0
        prev_node = 0

        for customer in customers:
            travel_time = self.problem.distance_matrix[prev_node][customer]
            arrival_time = current_time + travel_time
            tw_start, tw_end = self.problem.time_windows[customer]

            if arrival_time > tw_end:
                self._tw_feasibility_cache[route_key] = False
                return False

            service_start = max(arrival_time, tw_start)
            service_time = self.problem.service_time[customer]
            service_end = service_start + service_time

            if service_end > tw_end:
                self._tw_feasibility_cache[route_key] = False
                return False

            current_time = service_end
            prev_node = customer

        depot_travel = self.problem.distance_matrix[prev_node][0]
        depot_arrival = current_time + depot_travel
        depot_tw_end = self.problem.time_windows[0][1]

        if depot_arrival > depot_tw_end:
            self._tw_feasibility_cache[route_key] = False
            return False

        self._tw_feasibility_cache[route_key] = True
        return True

    def _calculate_insertion_cost_with_tw(
        self,
        route: List[int],
        customer: int,
        position: int
    ) -> Tuple[float, bool]:
        if position < 0 or position > len(route):
            return float('inf'), False

        new_route = route[:position] + [customer] + route[position:]

        if not self._validate_route_capacity(new_route):
            return float('inf'), False

        if not self._validate_route_time_windows(new_route):
            return float('inf'), False

        old_distance = self._calculate_route_distance(route)
        new_distance = self._calculate_route_distance(new_route)
        cost = new_distance - old_distance

        return cost, True

    def _split_route_if_needed(self, route: List[int], max_customers: int = 10) -> List[List[int]]:
        if not route:
            return []

        if len(route) <= max_customers and self._validate_route_time_windows(route):
            return [route]

        segments = []
        current_segment = []

        for customer in route:
            test_segment = current_segment + [customer]

            is_valid = (
                len(test_segment) <= max_customers and
                self._validate_route_capacity(test_segment) and
                self._validate_route_time_windows(test_segment)
            )

            if is_valid:
                current_segment.append(customer)
            else:
                if current_segment:
                    segments.append(current_segment)

                if self._validate_route_time_windows([customer]):
                    current_segment = [customer]
                else:
                    self._print(f"WARNING: Customer {customer} has infeasible time window")
                    current_segment = []

        if current_segment:
            segments.append(current_segment)

        return segments if segments else []

    def _validate_visit_constraints(self, solution: Solution) -> bool:
        expected_customers = set(range(1, self.problem.num_customers))
        served_customers = set(solution.get_all_customers())

        if expected_customers != served_customers:
            return False

        all_customers = solution.get_all_customers()
        return len(all_customers) == len(set(all_customers))

    def _validate_subtour_constraints(self, solution: Solution) -> bool:
        for route in solution.routes.values():
            if route.customers and len(route.customers) != len(set(route.customers)):
                return False
        return True

    def _validate_all_constraints(self, solution: Solution) -> bool:
        if not self._validate_visit_constraints(solution):
            return False

        for route in solution.routes.values():
            if route.customers:
                if not self._validate_route_capacity(route.customers):
                    return False
                if not self._validate_route_time_windows(route.customers):
                    return False

        return self._validate_subtour_constraints(solution)

    def _generate_initial_solution(self) -> Solution:
        from .construction.hybrid_construction import HybridConstructionGenerator

        generator = HybridConstructionGenerator(
            seed=self.seed, num_solutions=5, verbose=self.verbose
        )
        solution = generator.generate(self.problem)

        if not self._validate_all_constraints(solution):
            solution = self._repair_solution_constraints(solution)

        return solution

    def _repair_solution_constraints(self, solution: Solution) -> Solution:
        all_customers = set(solution.get_all_customers())
        expected_customers = set(range(1, self.problem.num_customers))
        missing_customers = expected_customers - all_customers

        if missing_customers:
            self._print(f"Warning: Repairing solution with {len(missing_customers)} missing customers")
            solution = self._force_insert_missing_customers(solution, missing_customers)

        is_complete, still_missing, _ = self._verify_customer_coverage(solution)
        if not is_complete:
            self._print(f"Error: Still missing customers after repair: {still_missing}")

        return solution

    def _select_operator(self, weights: List[float]) -> int:
        total_weight = sum(weights)
        if total_weight == 0:
            return random.randint(0, len(weights) - 1)

        r = random.uniform(0, total_weight)
        cumulative = 0.0

        for i, weight in enumerate(weights):
            cumulative += weight
            if r <= cumulative:
                return i

        return len(weights) - 1

    def _clear_caches(self):
        self._distance_cache.clear()
        self._tw_feasibility_cache.clear()
        self._capacity_feasibility_cache.clear()

    def _update_scores(self, destroy_idx: int, repair_idx: int, score: int) -> None:
        self.destroy_scores[destroy_idx] += score
        self.repair_scores[repair_idx] += score
        self.destroy_usage[destroy_idx] += 1
        self.repair_usage[repair_idx] += 1

    def _update_weights(self) -> None:
        if len(self._distance_cache) > self.CACHE_SIZE_LIMIT:
            self._clear_caches()

        self._update_operator_weights(
            self.destroy_weights,
            self.destroy_scores,
            self.destroy_usage
        )
        self._update_operator_weights(
            self.repair_weights,
            self.repair_scores,
            self.repair_usage
        )

        self.destroy_scores = [0.0] * len(self.destroy_operators)
        self.repair_scores = [0.0] * len(self.repair_operators)
        self.destroy_usage = [0] * len(self.destroy_operators)
        self.repair_usage = [0] * len(self.repair_operators)

    def _update_operator_weights(
            self,
            weights: List[float],
            scores: List[float],
            usage: List[int]
    ) -> None:
        for i in range(len(weights)):
            if usage[i] > 0:
                avg_score = scores[i] / usage[i]
                weights[i] = (
                    weights[i] * (1 - self.decay_factor) +
                    avg_score * self.decay_factor
                )

    def _verify_customer_coverage(
            self, solution: Solution
    ) -> Tuple[bool, Set[int], Set[int]]:
        expected_customers = set(range(1, self.problem.num_customers))
        served_customers = set(solution.get_all_customers())

        missing = expected_customers - served_customers
        extra = served_customers - expected_customers

        return len(missing) == 0 and len(extra) == 0, missing, extra

    def _force_insert_missing_customers(
            self, solution: Solution, missing_customers: Set[int]
        ) -> Solution:
        if not missing_customers:
            return solution

        all_customers = []
        for route in solution.routes.values():
            all_customers.extend(route.customers)

        duplicates = set([c for c in all_customers if all_customers.count(c) > 1])
        if duplicates:
            self._print(f"Removing {len(duplicates)} duplicates before insertion...")
            solution = self._remove_duplicates(solution)

        if self._has_valid_data(self.problem.time_windows):
            sorted_missing = sorted(
                missing_customers,
                key=lambda c: self.problem.time_windows[c][0]
            )
        else:
            sorted_missing = sorted(missing_customers)

        for customer in sorted_missing:
            inserted = False
            best_cost = float('inf')
            best_route_id = None
            best_position = None

            for route_id, route in solution.routes.items():
                for pos in range(len(route.customers) + 1):
                    cost, feasible = self._calculate_insertion_cost_with_tw(
                        route.customers, customer, pos
                    )

                    if feasible and cost < best_cost:
                        best_cost = cost
                        best_route_id = route_id
                        best_position = pos

            if best_route_id is not None:
                solution.routes[best_route_id].customers.insert(best_position, customer)
                inserted = True

            if not inserted:
                new_route_id = max(solution.routes.keys(), default=0) + 1
                new_route_customers = [customer]

                if self._validate_route_time_windows(new_route_customers):
                    from ...core.route import Route
                    solution.routes[new_route_id] = Route(
                        vehicle_id=new_route_id,
                        customers=new_route_customers
                    )
                    self._print(
                        f"  Customer {customer} placed in new route #{new_route_id} "
                        f"(TW: {self.problem.time_windows[customer]})"
                    )
                else:
                    self._print(
                        f"  WARNING: Customer {customer} has infeasible time window "
                        f"{self.problem.time_windows[customer]}"
                    )

        return solution

    def _calculate_route_arrival_times(self, customers: List[int]) -> Optional[List[Tuple[int, float, float]]]:
        if not customers or not self._has_valid_data(self.problem.time_windows):
            return []

        times = []
        current_time = 0.0
        prev_node = 0

        for customer in customers:
            travel_time = self.problem.distance_matrix[prev_node][customer]
            arrival_time = current_time + travel_time
            tw_start, tw_end = self.problem.time_windows[customer]

            if arrival_time > tw_end:
                return None

            service_start = max(arrival_time, tw_start)
            service_time = self.problem.service_time[customer]
            service_end = service_start + service_time

            if service_end > tw_end:
                return None

            times.append((customer, arrival_time, service_start))
            current_time = service_end
            prev_node = customer

        depot_travel = self.problem.distance_matrix[prev_node][0]
        depot_arrival = current_time + depot_travel
        depot_tw_end = self.problem.time_windows[0][1]

        if depot_arrival > depot_tw_end:
            return None

        return times

    def _comprehensive_solution_validation(self, solution: Solution) -> Tuple[bool, List[str]]:
        violations = []

        all_customers = []
        for route in solution.routes.values():
            all_customers.extend(route.customers)

        duplicates = set([c for c in all_customers if all_customers.count(c) > 1])
        if duplicates:
            for customer in duplicates:
                routes_with_customer = [
                    route_id for route_id, route in solution.routes.items()
                    if customer in route.customers
                ]
                violations.append(
                    f"INVALID: Customer {customer} visited {all_customers.count(customer)} times "
                    f"in routes: {routes_with_customer}"
                )

        expected_customers = set(range(1, self.problem.num_customers))
        served_customers = set(all_customers)
        missing = expected_customers - served_customers

        if missing:
            violations.append(
                f"INVALID: {len(missing)} missing customers: {sorted(missing)}"
            )

        extra = served_customers - expected_customers
        if extra:
            violations.append(
                f"INVALID: {len(extra)} invalid customers: {sorted(extra)}"
            )

        for route_id, route in solution.routes.items():
            if route.customers:
                total_demand = sum(self.problem.demands[c] for c in route.customers)
                if total_demand > self.problem.capacity:
                    violations.append(
                        f"INVALID: Route #{route_id}: capacity exceeded "
                        f"({total_demand}/{self.problem.capacity})"
                    )

        if self._has_valid_data(self.problem.time_windows):
            for route_id, route in solution.routes.items():
                if not route.customers:
                    continue

                arrival_times = self._calculate_route_arrival_times(route.customers)

                if arrival_times is None:
                    current_time = 0.0
                    prev_node = 0

                    for customer in route.customers:
                        travel_time = self.problem.distance_matrix[prev_node][customer]
                        arrival_time = current_time + travel_time
                        tw_start, tw_end = self.problem.time_windows[customer]

                        if arrival_time > tw_end:
                            violations.append(
                                f"INVALID: Route #{route_id}: Customer {customer} "
                                f"arrival {arrival_time:.1f} > due {tw_end} "
                                f"(TW: [{tw_start}, {tw_end}], route length: {len(route.customers)})"
                            )
                            break

                        service_start = max(arrival_time, tw_start)
                        service_time = self.problem.service_time[customer]
                        current_time = service_start + service_time
                        prev_node = customer

        for route_id, route in solution.routes.items():
            if route.customers:
                if 0 in route.customers:
                    violations.append(
                        f"INVALID: Route #{route_id}: depot (0) found in customers"
                    )

        is_valid = len(violations) == 0

        return is_valid, violations

    def _print_validation_report(self, solution: Solution, title: str = "Validation Report"):
        is_valid, violations = self._comprehensive_solution_validation(solution)

        self._print(f"\n{'=' * 60}")
        self._print(f"{title}")
        self._print(f"{'=' * 60}")

        if is_valid:
            self._print("VALID SOLUTION")
            self._print(f"   - All {self.problem.num_customers - 1} customers visited exactly once")
            self._print(f"   - All capacity constraints satisfied")
            if self._has_valid_data(self.problem.time_windows):
                self._print(f"   - All time windows satisfied")
        else:
            self._print("INVALID SOLUTION")
            self._print(f"\n{len(violations)} violation(s) detected:\n")
            for i, violation in enumerate(violations, 1):
                self._print(f"{i}. {violation}")

        self._print(f"{'=' * 60}\n")

        return is_valid

    def _comprehensive_repair(self, solution: Solution) -> Solution:
        self._print_validation_report(solution, "Before Repair")

        all_customers = solution.get_all_customers()
        if len(all_customers) != len(set(all_customers)):
            self._print("Removing duplicate customers...")
            solution = self._remove_duplicates(solution)

        routes_to_split = []
        for route_id, route in solution.routes.items():
            if (len(route.customers) > 10 and
                not self._validate_route_time_windows(route.customers)):
                routes_to_split.append(route_id)

        if routes_to_split:
            self._print(f"Splitting {len(routes_to_split)} routes with TW violations...")
            new_route_id = max(solution.routes.keys(), default=0) + 1

            for route_id in routes_to_split:
                original_route = solution.routes[route_id].customers
                segments = self._split_route_if_needed(original_route)

                if len(segments) > 1:
                    solution.routes[route_id].customers = segments[0]

                    for segment in segments[1:]:
                        from ...core.route import Route
                        solution.routes[new_route_id] = Route(
                            vehicle_id=new_route_id,
                            customers=segment
                        )
                        new_route_id += 1

                    self._print(
                        f"  Route #{route_id} split into {len(segments)} routes "
                        f"(sizes: {[len(s) for s in segments]})"
                    )

        is_complete, missing, _ = self._verify_customer_coverage(solution)
        if not is_complete:
            self._print(f"Inserting {len(missing)} missing customers...")
            solution = self._force_insert_missing_customers(solution, missing)

        empty_routes = [rid for rid, route in solution.routes.items() if not route.customers]
        for rid in empty_routes:
            del solution.routes[rid]

        is_valid = self._print_validation_report(solution, "After Repair")

        if not is_valid:
            self._print("ERROR: Failed to repair solution completely")

        return solution

    def _remove_duplicates(self, solution: Solution) -> Solution:
        customer_occurrences = {}

        for route_id, route in solution.routes.items():
            for idx, customer in enumerate(route.customers):
                if customer not in customer_occurrences:
                    customer_occurrences[customer] = (route_id, idx)

        for route_id, route in solution.routes.items():
            cleaned_customers = []
            for customer in route.customers:
                first_route, _ = customer_occurrences[customer]
                if first_route == route_id:
                    cleaned_customers.append(customer)
            route.customers = cleaned_customers

        return solution

    def _check_gap_criterion(
            self,
            best_solution: Solution,
            optimal_cost: float,
            iteration: int
    ) -> bool:
        if self.gap_calculator is None or optimal_cost is None:
            return False

        gap_result = self.gap_calculator.calculate_gap(
            self.instance_name,
            solution_cost=best_solution.total_distance,
            optimal_cost=optimal_cost
        )
        current_gap = gap_result['gap_percent']

        self._print(
            f"Iteration {iteration}: New best = {best_solution.total_distance:.2f}, "
            f"Gap = {current_gap:.2f}%"
        )

        if current_gap <= self.target_gap:
            self._print(f"\n{'=' * 60}")
            self._print(f"Target gap of {self.target_gap}% reached!")
            self._print(f"Final gap: {current_gap:.2f}%")
            self._print(f"Optimal cost: {optimal_cost:.2f}")
            self._print(f"Solution cost: {best_solution.total_distance:.2f}")
            self._print(f"{'=' * 60}")
            return True

        return False

    def _load_optimal_cost(self) -> Optional[float]:
        if self.gap_calculator is None:
            return None

        try:
            optimal_cost = self.gap_calculator._load_optimal_cost(self.instance_name)
            self._print(f"Target gap: {self.target_gap}%, Optimal cost: {optimal_cost:.2f}")
            return optimal_cost
        except FileNotFoundError:
            self._print("Warning: Optimal solution not found, gap criterion disabled")
            self.gap_calculator = None
            return None

    def _print_initial_solution_info(self, solution: Solution) -> None:
        self._print(f"Initial solution: {solution.total_distance:.2f}")
        self._print(
            f"Initial customers served: "
            f"{len(solution.get_all_customers())}/{self.problem.num_customers - 1}"
        )
        self._print(f"Initial constraint validation: {self._validate_all_constraints(solution)}")

    def _print_final_solution_info(self, solution: Solution, total_time: float) -> None:
        self._print(f"ALNS completed in {total_time:.2f}s")
        self._print(f"Final best solution: {solution.total_distance:.2f}")
        self._print(f"Vehicles used: {solution.num_vehicles_used}")
        self._print(f"Total improvements saved: {self.improvement_count}")

        total_cache_requests = self._cache_hits + self._cache_misses
        if total_cache_requests > 0:
            cache_hit_rate = (self._cache_hits / total_cache_requests) * 100
            self._print(
                f"Cache hit rate: {cache_hit_rate:.2f}% "
                f"({self._cache_hits}/{total_cache_requests})"
            )

    def _process_new_solution(
            self,
            new_solution: Solution,
            current_solution: Solution,
            best_solution: Solution,
            optimal_cost: Optional[float],
            iteration: int
    ) -> Tuple[Solution, Solution, int, bool]:
        score = self.SCORE_REJECTED
        accept = False
        should_break = False

        is_complete, missing, _ = self._verify_customer_coverage(new_solution)
        if not is_complete:
            return current_solution, best_solution, self.SCORE_REJECTED, False

        all_routes_valid = True
        for route_id, route in new_solution.routes.items():
            if route.customers and not self._validate_route_time_windows(route.customers):
                all_routes_valid = False
                if self.verbose and iteration % 100 == 0:
                    self._print(f"Iteration {iteration}: Rejecting solution - Route #{route_id} violates TW")
                break

        if not all_routes_valid:
            return current_solution, best_solution, self.SCORE_REJECTED, False

        if new_solution.total_distance < best_solution.total_distance:
            best_solution = new_solution.copy()
            current_solution = new_solution
            score = self.SCORE_NEW_BEST
            accept = True
            self.improvement_count += 1

            if self._check_gap_criterion(best_solution, optimal_cost, iteration):
                should_break = True

            if self.save_iterations:
                self._save_solution_iteration(best_solution, iteration)

        elif new_solution.total_distance < current_solution.total_distance:
            current_solution = new_solution
            score = self.SCORE_BETTER
            accept = True

        elif self.acceptance.accept(current_solution, new_solution):
            current_solution = new_solution
            score = self.SCORE_ACCEPTED
            accept = True

        return current_solution, best_solution, score, should_break

    def solve(self) -> Solution:
        current_solution = self._generate_initial_solution()
        is_complete, missing, _ = self._verify_customer_coverage(current_solution)
        if not is_complete:
            current_solution = self._force_insert_missing_customers(current_solution, missing)

        current_solution.total_distance = self._calculate_solution_distance(current_solution)
        best_solution = current_solution.copy()

        if self.save_iterations:
            self._save_solution_iteration(best_solution, 0)

        self._print_initial_solution_info(current_solution)
        optimal_cost = self._load_optimal_cost()

        iteration = 0
        start_time = time.time()

        while iteration < self.max_iterations and not self.acceptance.is_finished():
            destroy_idx = self._select_operator(self.destroy_weights)
            repair_idx = self._select_operator(self.repair_weights)

            partial_solution, removed_clients = self.destroy_operators[destroy_idx](
                current_solution, removal_rate=0.3
            )
            new_solution = self.repair_operators[repair_idx](partial_solution, removed_clients)

            is_complete, missing, _ = self._verify_customer_coverage(new_solution)
            if not is_complete:
                new_solution = self._force_insert_missing_customers(new_solution, missing)

            if not self._validate_all_constraints(new_solution):
                new_solution = self._repair_solution_constraints(new_solution)

            new_solution.total_distance = self._calculate_solution_distance(new_solution)

            current_solution, best_solution, score, should_break = self._process_new_solution(
                new_solution, current_solution, best_solution, optimal_cost, iteration
            )

            if should_break:
                break

            self._update_scores(destroy_idx, repair_idx, score)

            if (iteration + 1) % self.segment_size == 0:
                self._update_weights()

            self.acceptance.cool_down()
            iteration += 1

            if iteration % 100 == 0:
                self._print(
                    f"Iteration {iteration}: Best={best_solution.total_distance:.2f}, "
                    f"Current={current_solution.total_distance:.2f}, "
                    f"Temp={self.acceptance.temperature:.2f}"
                )

        is_complete, missing, _ = self._verify_customer_coverage(best_solution)
        if not is_complete:
            best_solution = self._force_insert_missing_customers(best_solution, missing)

        final_validation = self._validate_all_constraints(best_solution)
        self._print(f"Final constraint validation: {final_validation}")

        total_time = time.time() - start_time
        self._print_final_solution_info(best_solution, total_time)

        best_solution = self._comprehensive_repair(best_solution)

        return best_solution


class ParallelALNS(ALNS):
    """Parallel version of ALNS using multiple CPU cores."""

    def __init__(
            self,
            problem: Problem,
            max_iterations: int = 1000,
            segment_size: int = 100,
            decay_factor: float = 0.05,
            instance_name: str = "instance",
            run_number: int = 1,
            save_iterations: bool = True,
            seed: Optional[int] = None,
            num_processes: Optional[int] = None,
            target_gap: Optional[float] = None,
            verbose: bool = True,
    ):
        super().__init__(
            problem=problem,
            max_iterations=max_iterations,
            segment_size=segment_size,
            decay_factor=decay_factor,
            instance_name=instance_name,
            run_number=run_number,
            save_iterations=save_iterations,
            seed=seed,
            target_gap=target_gap,
            verbose=verbose,
        )
        self._ls_protection_counter = 0
        self.num_processes = num_processes or mp.cpu_count()
        self.use_local_search = False
        self.use_intensification = False
        self.ls_frequency = 50
        self.intensification_frequency = 100
        self.elite_pool = None

        self._print(f"Using {self.num_processes} CPU cores for parallel ALNS")

    def _parallel_destroy_repair(self, task):
        solution, destroy_idx, repair_idx = task

        partial_solution, removed_clients = self.destroy_operators[destroy_idx](
            solution, removal_rate=0.3
        )
        new_solution = self.repair_operators[repair_idx](partial_solution, removed_clients)

        is_complete, missing, _ = self._verify_customer_coverage(new_solution)
        if not is_complete:
            new_solution = self._force_insert_missing_customers(new_solution, missing)

        if not self._validate_all_constraints(new_solution):
            new_solution = self._repair_solution_constraints(new_solution)

        new_solution.total_distance = self._calculate_solution_distance(new_solution)
        return new_solution

    def solve(self) -> Solution:
        current_solution = self._generate_initial_solution()
        is_complete, missing, _ = self._verify_customer_coverage(current_solution)
        if not is_complete:
            current_solution = self._force_insert_missing_customers(current_solution, missing)

        current_solution.total_distance = self._calculate_solution_distance(current_solution)
        best_solution = current_solution.copy()

        if self.use_intensification and self.elite_pool is not None:
            self.elite_pool.add(best_solution)

        if self.save_iterations:
            self._save_solution_iteration(best_solution, 0)

        self._print(f"Initial solution: {current_solution.total_distance:.2f}")
        optimal_cost = self._load_optimal_cost()

        iteration = 0
        start_time = time.time()
        num_candidates = self.num_processes

        self._print(f"Using {num_candidates} parallel candidates per iteration")

        pbar = tqdm(
            total=self.max_iterations,
            desc="Parallel ALNS",
            unit="iter",
            bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]",
        )

        with ProcessPoolExecutor(max_workers=self.num_processes) as executor:
            while iteration < self.max_iterations and not self.acceptance.is_finished():
                tasks = [
                    (
                        current_solution,
                        self._select_operator(self.destroy_weights),
                        self._select_operator(self.repair_weights)
                    )
                    for _ in range(num_candidates)
                ]

                futures = [executor.submit(self._parallel_destroy_repair, task) for task in tasks]
                candidates = [f.result() for f in futures]

                valid_candidates = [c for c in candidates if c is not None]
                if not valid_candidates:
                    iteration += 1
                    pbar.update(1)
                    continue

                new_solution = min(valid_candidates, key=lambda s: s.total_distance)
                best_idx = candidates.index(new_solution)
                destroy_idx, repair_idx = tasks[best_idx][1], tasks[best_idx][2]

                score = self.SCORE_REJECTED

                if new_solution.total_distance < best_solution.total_distance:
                    best_solution = new_solution.copy()
                    current_solution = new_solution
                    score = self.SCORE_NEW_BEST
                    self.improvement_count += 1

                    if self._check_gap_criterion(best_solution, optimal_cost, iteration):
                        pbar.close()
                        break

                    if self.save_iterations:
                        self._save_solution_iteration(best_solution, iteration)

                elif new_solution.total_distance < current_solution.total_distance:
                    current_solution = new_solution
                    score = self.SCORE_BETTER

                elif self.acceptance.accept(current_solution, new_solution):
                    current_solution = new_solution
                    score = self.SCORE_ACCEPTED

                self._update_scores(destroy_idx, repair_idx, score)

                if (iteration + 1) % self.segment_size == 0:
                    self._update_weights()

                self.acceptance.cool_down()
                iteration += 1
                pbar.update(1)

        pbar.close()

        total_time = time.time() - start_time
        self._print("\n" + "=" * 60)
        self._print(f"Parallel ALNS completed in {total_time:.2f}s")
        self._print(f"Final best solution: {best_solution.total_distance:.2f}")
        self._print("=" * 60)

        return best_solution


class HybridALNS(ParallelALNS):
    """Hybrid ALNS with local search and intensification."""

    def __init__(
            self,
            problem: Problem,
            use_local_search: bool = True,
            use_intensification: bool = True,
            seed: Optional[int] = None,
            ls_frequency: int = 50,
            intensification_frequency: int = 100,
            target_gap: Optional[float] = None,
            verbose: bool = True,
            **kwargs,
    ):
        super().__init__(
            problem=problem,
            seed=seed,
            target_gap=target_gap,
            verbose=verbose,
            **kwargs
        )
        self.use_local_search = use_local_search
        self.use_intensification = use_intensification
        self.ls_frequency = ls_frequency
        self.intensification_frequency = intensification_frequency
        self._stagnation_counter = 0
        self._last_best_distance = float('inf')
        self._diversification_threshold = 100

        if use_local_search:
            from .local_search.two_opt import TwoOpt
            from .local_search.relocate import Relocate
            from .local_search.exchange import Exchange

            self.two_opt = TwoOpt(self.problem)
            self.relocate = Relocate(self.problem)
            self.exchange = Exchange(self.problem)

        if use_intensification:
            from .intensification.elite_pool import ElitePool
            from .intensification.path_relinking import PathRelinking

            self.elite_pool = ElitePool(max_size=10, min_diversity=5)
            self.path_relinking = PathRelinking(self.problem, max_steps=20)