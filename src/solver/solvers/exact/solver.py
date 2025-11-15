import os
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from ortools.sat.python import cp_model
from typing import Tuple, Optional, Dict, List, Union
import numpy as np

from ...core.problem import Problem
from ...core.solution import Solution
from ...constraints import (
    VisitConstraints,
    DepotConstraints,
    FlowConstraints,
    CapacityConstraints,
    SubtourConstraints,
    TimeWindowConstraints
)


class BaseSolver:
    """Base class with shared functionality for CVRP solvers."""

    def __init__(self, time_limit: int = 60, scale_factor: int = 100):
        """Initialize the base solver.

        Args:
            time_limit: Maximum solving time in seconds
            scale_factor: Multiplier to convert floats to integers (default: 100)
        """
        self.time_limit = time_limit
        self.scale_factor = scale_factor

    # ==================== Data Scaling Methods ====================

    def _scale_distance_matrix(
            self,
            distance_matrix: Union[np.ndarray, List[List[float]]],
            n: int
    ) -> List[List[int]]:
        """Scale distance matrix from floats to integers."""
        return [
            [int(distance_matrix[i][j] * self.scale_factor) for j in range(n)]
            for i in range(n)
        ]

    def _scale_time_windows(
            self,
            time_windows: Optional[List[Tuple[float, float]]]
    ) -> List[Tuple[int, int]]:
        """Scale time windows from floats to integers."""
        if time_windows is None:
            return []
        return [
            (int(tw[0] * self.scale_factor), int(tw[1] * self.scale_factor))
            for tw in time_windows
        ]

    def _scale_service_times(
            self,
            service_times: Optional[Union[np.ndarray, List[float]]]
    ) -> List[int]:
        """Scale service times from floats to integers."""
        if service_times is None:
            return []
        return [int(s * self.scale_factor) for s in service_times]

    def _unscale_cost(self, scaled_cost: int) -> float:
        """Convert scaled integer cost back to original float scale."""
        return scaled_cost / self.scale_factor

    # ==================== CP-SAT Shared Methods ====================

    def _create_arc_variables(
            self,
            model: cp_model.CpModel,
            n: int,
            num_vehicles: int
    ) -> Dict[Tuple[int, int, int], cp_model.IntVar]:
        """Create binary decision variables X[i,j,k]."""
        X = {}
        for i in range(n):
            for j in range(n):
                if i != j:
                    for k in range(num_vehicles):
                        X[i, j, k] = model.NewBoolVar(f"X_{i}_{j}_{k}")
        return X

    def _set_distance_objective(
            self,
            model: cp_model.CpModel,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            dist_int: List[List[int]]
    ):
        """Set objective function: minimize total travel distance."""
        objective_terms = [
            var * dist_int[i][j]
            for (i, j, k), var in X.items()
        ]
        model.Minimize(sum(objective_terms))

    def _create_configured_solver(self) -> cp_model.CpSolver:
        """Create and configure CP-SAT solver with optimal parameters."""
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = os.cpu_count()
        solver.parameters.max_time_in_seconds = self.time_limit
        solver.parameters.log_search_progress = False
        return solver

    def _extract_all_routes(
            self,
            solver: cp_model.CpSolver,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            n: int,
            num_vehicles: int
    ) -> Dict[int, List[int]]:
        """Extract all vehicle routes from solution."""
        routes = {}
        for k in range(num_vehicles):
            route = self._extract_single_route(solver, X, n, k)
            if route:
                routes[k] = route
        return routes

    def _extract_single_route(
            self,
            solver: cp_model.CpSolver,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            n: int,
            vehicle_id: int
    ) -> List[int]:
        """Extract route for a single vehicle by following arcs from depot."""
        route = []
        current = 0
        visited = {0}

        while True:
            next_nodes = [
                j for j in range(n)
                if j not in visited
                and solver.Value(X[current, j, vehicle_id]) == 1
            ]

            if not next_nodes or next_nodes[0] == 0:
                break

            next_node = next_nodes[0]
            route.append(next_node)
            visited.add(next_node)
            current = next_node

        return route


class CVRPSolver(BaseSolver):
    """Exact solver for CVRP using Google OR-Tools CP-SAT."""

    def solve(
            self,
            problem: Problem
    ) -> Tuple[Optional[Solution], Optional[float], bool]:
        """Solve CVRP using CP-SAT.

        Args:
            problem: CVRP problem instance

        Returns:
            Tuple of (Solution, cost, is_optimal)
        """
        model = cp_model.CpModel()

        # Scale problem data to integers
        dist_int = self._scale_distance_matrix(
            problem.distance_matrix,
            problem.num_customers
        )

        # Create decision variables
        X = self._create_arc_variables(
            model,
            problem.num_customers,
            problem.num_vehicles
        )

        # Set objective and add constraints
        self._set_distance_objective(model, X, dist_int)
        self._add_all_constraints(model, X, problem)

        # Solve and extract solution
        solver = self._create_configured_solver()
        status = solver.Solve(model)

        return self._extract_solution(
            solver,
            status,
            X,
            problem.num_customers,
            problem.num_vehicles
        )

    def _add_all_constraints(
            self,
            model: cp_model.CpModel,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            problem: Problem
    ):
        """Add all CVRP constraints."""
        n = problem.num_customers
        K = list(range(problem.num_vehicles))

        # Core routing constraints
        VisitConstraints.add_visit_once(model, X, n, K)
        DepotConstraints.add_depot_constraints(model, X, n, K)
        FlowConstraints.add_flow_conservation(model, X, n, K)

        # Capacity constraints (if demands provided)
        if problem.demands is not None and problem.capacity is not None:
            CapacityConstraints.add_capacity_constraints(
                model,
                X,
                problem.demands,
                problem.capacity,
                n,
                K
            )

        # Prevent subtours
        SubtourConstraints.add_subtour_elimination(model, X, n, K)

    def _extract_solution(
            self,
            solver: cp_model.CpSolver,
            status: int,
            X: Dict[Tuple[int, int, int], cp_model.IntVar],
            n: int,
            num_vehicles: int
    ) -> Tuple[Optional[Solution], Optional[float], bool]:
        """Extract solution from solved CP-SAT model."""
        if status not in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
            return None, None, False

        routes = self._extract_all_routes(solver, X, n, num_vehicles)
        total_cost = self._unscale_cost(solver.ObjectiveValue())
        is_optimal = (status == cp_model.OPTIMAL)

        solution = Solution.from_dict(routes, total_cost)
        solution.is_feasible = True

        return solution, total_cost, is_optimal


class CVRPTWSolver(BaseSolver):
    """Exact solver for CVRPTW using Google OR-Tools routing library."""

    def solve(
            self,
            problem: Problem
    ) -> Tuple[Optional[Solution], Optional[float], bool]:
        """Solve CVRPTW using OR-Tools routing library.

        Args:
            problem: CVRPTW problem instance

        Returns:
            Tuple of (Solution, cost, is_optimal)
        """
        # Scale all problem data
        dist_int = self._scale_distance_matrix(
            problem.distance_matrix,
            problem.num_customers
        )
        tw_int = self._scale_time_windows(problem.time_windows)
        service_int = self._scale_service_times(problem.service_time)

        # Create routing model
        manager = self._create_routing_manager(problem)
        routing = self._create_routing_model(manager, problem.num_vehicles)

        # Add constraints
        self._add_distance_constraint(routing, manager, dist_int)

        if problem.demands is not None and problem.capacity is not None:
            self._add_capacity_constraint(
                routing,
                manager,
                problem.demands,
                problem.capacity,
                problem.num_vehicles
            )

        if problem.time_windows is not None and problem.service_time is not None:
            TimeWindowConstraints.add_time_window_constraint(
                routing,
                manager,
                dist_int,
                service_int,
                tw_int,
                problem.num_customers,
                problem.num_vehicles
            )

        # Solve
        search_params = self._create_search_parameters(routing)
        solution = routing.SolveWithParameters(search_params)

        if not solution:
            return None, None, False

        return self._extract_solution(
            routing,
            manager,
            solution,
            problem.num_vehicles
        )

    # ==================== Routing Model Setup ====================

    def _create_routing_manager(
            self,
            problem: Problem
    ) -> pywrapcp.RoutingIndexManager:
        """Create routing index manager."""
        return pywrapcp.RoutingIndexManager(
            problem.num_customers,
            problem.num_vehicles,
            0  # depot index
        )

    def _create_routing_model(
            self,
            manager: pywrapcp.RoutingIndexManager,
            num_vehicles: int
    ) -> pywrapcp.RoutingModel:
        """Create routing model."""
        return pywrapcp.RoutingModel(manager)

    def _add_distance_constraint(
            self,
            routing: pywrapcp.RoutingModel,
            manager: pywrapcp.RoutingIndexManager,
            dist_int: List[List[int]]
    ):
        """Add distance cost constraint to routing model."""
        def distance_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return dist_int[from_node][to_node]

        transit_callback_index = routing.RegisterTransitCallback(distance_callback)
        routing.SetArcCostEvaluatorOfAllVehicles(transit_callback_index)

    def _add_capacity_constraint(
            self,
            routing: pywrapcp.RoutingModel,
            manager: pywrapcp.RoutingIndexManager,
            demands: Union[np.ndarray, List[float]],
            capacity: float,
            num_vehicles: int
    ):
        """Add vehicle capacity constraint to routing model."""
        def demand_callback(from_index):
            from_node = manager.IndexToNode(from_index)
            return demands[from_node]

        demand_callback_index = routing.RegisterUnaryTransitCallback(demand_callback)
        routing.AddDimensionWithVehicleCapacity(
            demand_callback_index,
            0,  # no slack
            [capacity] * num_vehicles,
            True,  # start cumul to zero
            'Capacity'
        )

    def _create_search_parameters(
            self,
            routing: pywrapcp.RoutingModel
    ) -> pywrapcp.DefaultRoutingSearchParameters:
        """Configure search parameters for routing solver."""
        search_params = pywrapcp.DefaultRoutingSearchParameters()
        search_params.first_solution_strategy = (
            routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
        )
        search_params.local_search_metaheuristic = (
            routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
        )
        search_params.time_limit.seconds = self.time_limit
        search_params.log_search = False
        return search_params

    # ==================== Solution Extraction ====================

    def _extract_solution(
            self,
            routing: pywrapcp.RoutingModel,
            manager: pywrapcp.RoutingIndexManager,
            solution,
            num_vehicles: int
    ) -> Tuple[Solution, float, bool]:
        """Extract solution from routing model."""
        routes = {}

        for vehicle_id in range(num_vehicles):
            route = self._extract_vehicle_route(
                routing,
                manager,
                solution,
                vehicle_id
            )
            if route:
                routes[vehicle_id] = route

        total_cost = self._unscale_cost(solution.ObjectiveValue())
        is_optimal = (routing.status() == 1)

        solution_obj = Solution.from_dict(routes, total_cost)
        solution_obj.is_feasible = True

        return solution_obj, total_cost, is_optimal

    def _extract_vehicle_route(
            self,
            routing: pywrapcp.RoutingModel,
            manager: pywrapcp.RoutingIndexManager,
            solution,
            vehicle_id: int
    ) -> List[int]:
        """Extract route for a single vehicle from routing solution."""
        index = routing.Start(vehicle_id)
        route = []

        while not routing.IsEnd(index):
            node_index = manager.IndexToNode(index)
            if node_index != 0:  # Skip depot
                route.append(node_index)
            index = solution.Value(routing.NextVar(index))

        return route