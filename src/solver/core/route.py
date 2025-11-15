from typing import List

class Route:
    """Represents a vehicle route in a VRP solution."""

    def __init__(self, vehicle_id: int, customers: List[int] = None):
        """Initialize a route.

        Args:
            vehicle_id: ID of the vehicle assigned to this route
            customers: List of customer IDs in visit order
        """
        self.vehicle_id = vehicle_id
        self.customers = customers if customers else []
        self.load = 0
        self.distance = 0.0
        self.arrival_times = []

    def copy(self) -> 'Route':
        """Create a deep copy of the route."""
        new_route = Route(self.vehicle_id, self.customers.copy())
        new_route.load = self.load
        new_route.distance = self.distance
        new_route.arrival_times = self.arrival_times.copy()
        return new_route

    def add_customer(self, customer_id: int):
        """Add a customer to the end of the route."""
        self.customers.append(customer_id)

    def remove_customer(self, customer_id: int):
        """Remove a customer from the route."""
        if customer_id in self.customers:
            self.customers.remove(customer_id)

    def insert_customer(self, position: int, customer_id: int):
        """Insert a customer at a specific position."""
        self.customers.insert(position, customer_id)

    def is_empty(self) -> bool:
        """Check if the route has no customers."""
        return len(self.customers) == 0

    def __len__(self) -> int:
        return len(self.customers)

    def __repr__(self):
        return f"Route(vehicle={self.vehicle_id}, customers={self.customers})"