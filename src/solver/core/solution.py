from typing import Dict, List
from .route import Route

class Solution:
    """Represents a complete VRP solution."""

    def __init__(self, routes: Dict[int, Route] = None):
        """Initialize a solution.

        Args:
            routes: Dictionary mapping vehicle IDs to routes
        """
        self.routes = routes if routes else {}
        self.total_distance = 0.0
        self.num_vehicles_used = 0
        self.is_feasible = True

    @classmethod
    def from_dict(cls, routes_dict: Dict[int, List[int]], total_distance: float = 0.0) -> 'Solution':
        """Create a Solution from a dictionary of routes."""
        routes = {}
        for vehicle_id, customers in routes_dict.items():
            route = Route(vehicle_id, customers.copy())
            # Note: load and distance will be calculated separately
            routes[vehicle_id] = route

        solution = cls(routes)
        solution.num_vehicles_used = len(
            [r for r in routes.values() if r.customers])  # Fixed: check customers not is_empty()
        solution.total_distance = total_distance
        return solution

    def to_dict(self) -> Dict[int, List[int]]:
        """Convert solution to dictionary format."""
        return {vid: route.customers for vid, route in self.routes.items()}

    def add_route(self, route: Route):
        """Add a route to the solution."""
        self.routes[route.vehicle_id] = route
        if not route.is_empty():
            self.num_vehicles_used += 1

    def remove_route(self, vehicle_id: int):
        """Remove a route from the solution."""
        if vehicle_id in self.routes:
            if not self.routes[vehicle_id].is_empty():
                self.num_vehicles_used -= 1
            del self.routes[vehicle_id]

    def get_route(self, vehicle_id: int) -> Route:
        """Get route for a specific vehicle."""
        return self.routes.get(vehicle_id)

    def get_all_customers(self) -> List[int]:
        """Get all customers served in the solution."""
        customers = []
        for route in self.routes.values():
            customers.extend(route.customers)
        return customers

    def copy(self) -> 'Solution':
        """Create a deep copy of the solution."""
        new_routes = {vid: route.copy() for vid, route in self.routes.items()}
        new_solution = Solution(new_routes)
        new_solution.total_distance = self.total_distance
        new_solution.num_vehicles_used = self.num_vehicles_used
        new_solution.is_feasible = self.is_feasible
        return new_solution

    def __len__(self) -> int:
        return len(self.routes)

    def __repr__(self):
        return (f"Solution(vehicles_used={self.num_vehicles_used}, "
                f"distance={self.total_distance:.2f}, "
                f"feasible={self.is_feasible})")