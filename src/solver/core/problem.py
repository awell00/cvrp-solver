import numpy as np
from typing import List, Tuple, Optional


class Problem:
    """Represents a Vehicle Routing Problem instance."""

    def __init__(
            self,
            name: str,
            customers: List,
            vehicles: List,
            distance_matrix: np.ndarray,
            demands: Optional[np.ndarray] = None,
            service_time: Optional[np.ndarray] = None,
            time_windows: Optional[List[Tuple[float, float]]] = None,
            capacity: Optional[int] = None,
    ):
        """Initialize a Problem instance.

        Args:
            name: Problem identifier
            customers: List of customer objects
            vehicles: List of vehicle objects
            distance_matrix: Matrix of distances between locations
            demands: Customer demand values
            service_time: Service time at each location
            time_windows: Time window constraints for each location
            capacity: Vehicle capacity constraint
        """
        self.name = name
        self.customers = customers
        self.vehicles = vehicles
        self.distance_matrix = distance_matrix
        self.num_customers = len(customers)
        self.depot = customers[0]
        self.demands = demands
        self.service_time = service_time
        self.time_windows = time_windows
        self.capacity = capacity
        self.num_vehicles = len(vehicles)