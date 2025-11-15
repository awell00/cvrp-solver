from collections import Counter
from src.solver.core.problem import Problem
from src.solver.core.solution import Solution


def validity_cvrp(problem: Problem, solution: Solution) -> bool:
    """
    Checks the feasibility of a solution for a CVRP.

    Verifies:
        1. No vehicle exceeds its maximum capacity.
        2. Every customer is visited exactly once.
        3. The number of vehicles does not exceed the allowed maximum.

    Args:
        problem: Problem instance with demands, capacity, num_vehicles
        solution: Solution object with routes

    Returns:
        True if the solution is feasible, False otherwise.
    """
    # Too many vehicles
    if len(solution.routes) > problem.num_vehicles:
        return False

    # Capacity check
    if problem.demands is not None and problem.capacity is not None:
        for route in solution.routes.values():
            capacity = sum(problem.demands[c] for c in route.customers)
            if capacity > problem.capacity:
                return False

    # Each client visited exactly once
    all_clients = set(range(1, problem.num_customers))
    counter = Counter(
        customer
        for route in solution.routes.values()
        for customer in route.customers
    )

    missing_clients = all_clients - set(counter.keys())
    duplicate_clients = [client for client, count in counter.items() if count > 1]

    if missing_clients or duplicate_clients:
        return False

    return True


def validity_cvrptw(problem: Problem, solution: Solution) -> bool:
    """
    Checks the validity of a solution for CVRPTW with time windows.

    Verifies:
        1. The number of vehicles does not exceed the allowed maximum.
        2. No vehicle exceeds its capacity.
        3. Each customer is visited exactly once.
        4. Time windows are respected (allowing waiting if arriving early).

    Args:
        problem: Problem instance with all CVRPTW constraints
        solution: Solution object with routes

    Returns:
        True if the solution is feasible, False otherwise.
    """
    # Too many vehicles
    if len(solution.routes) > problem.num_vehicles:
        print("too many vehicles")
        return False

    # Capacity check
    if problem.demands is not None and problem.capacity is not None:
        for route in solution.routes.values():
            capacity = sum(problem.demands[c] for c in route.customers)
            if capacity > problem.capacity:
                return False

    # Each client visited exactly once
    all_clients = set(range(1, problem.num_customers))
    counter = Counter(
        customer
        for route in solution.routes.values()
        for customer in route.customers
    )

    missing_clients = all_clients - set(counter.keys())
    duplicate_clients = [client for client, count in counter.items() if count > 1]

    if missing_clients:
        print("Incohérence des clients visités : il en manque", missing_clients)
        return False
    if duplicate_clients:
        print("Incohérence des clients visités : des doublons", duplicate_clients)
        return False

    # Time window check
    if problem.time_windows is None or problem.service_time is None:
        return True

    distances = problem.distance_matrix
    tws = problem.time_windows
    service = problem.service_time

    for route in solution.routes.values():
        if route.is_empty():
            continue

        customers = route.customers
        current_time = 0
        current_time += distances[0][customers[0]]

        begin_tw, end_tw = tws[customers[0]]
        if current_time < begin_tw:
            current_time = begin_tw
        if current_time > end_tw:
            return False

        current_time += service[customers[0]]

        for i in range(len(customers) - 1):
            current_time += distances[customers[i]][customers[i + 1]]
            begin_tw, end_tw = tws[customers[i + 1]]
            if current_time < begin_tw:
                current_time = begin_tw
            if current_time > end_tw:
                return False
            current_time += service[customers[i + 1]]

    return True