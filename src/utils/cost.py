from src.solver.core.problem import Problem
from src.solver.core.solution import Solution


def calculate_cost(problem: Problem, solution: Solution) -> float:
    """
    Computes the total cost (cumulative distance) of a solution for a CVRP or CVRPTW instance.

    The total value includes:
        - The trip from the depot to the first customer.
        - The travel distances between consecutive customers.
        - The return trip from the last customer to the depot.

    Args:
        problem: Problem instance containing distance_matrix
        solution: Solution object with routes

    Returns:
        Total cost (sum of distances) for the entire solution.
    """
    distances = problem.distance_matrix
    total_value = 0.0

    for route in solution.routes.values():
        if route.is_empty():
            continue

        customers = route.customers

        # Depot → first customer
        total_value += distances[0][customers[0]]

        # Consecutive customers
        for i in range(len(customers) - 1):
            total_value += distances[customers[i]][customers[i + 1]]

        # Last customer → depot
        total_value += distances[customers[-1]][0]

    return total_value