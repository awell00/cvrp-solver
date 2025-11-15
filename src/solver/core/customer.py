from typing import Tuple


class Customer:
    """Represents a customer in the VRP problem.

    Attributes:
        id: Unique identifier for the customer
        coordinates: (x, y) coordinates of the customer location
        demand: Demand quantity for this customer
        time_window: (start, end) time window for service
        service_time: Time required to service this customer
        is_depot: Whether this customer is the depot
    """

    def __init__(
        self,
        id: int,
        coordinates: Tuple[float, float],
        demand: int,
        time_window: Tuple[int, int],
        service_time: int,
        is_depot: bool = False
    ):
        """Initialize a Customer instance.

        Args:
            id: Unique identifier for the customer
            coordinates: (x, y) coordinates of the customer location
            demand: Demand quantity for this customer
            time_window: (start, end) time window for service
            service_time: Time required to service this customer
            is_depot: Whether this customer is the depot (default: False)
        """
        self.id = id
        self.coordinates = coordinates
        self.demand = demand
        self.time_window = time_window
        self.service_time = service_time
        self.is_depot = is_depot

    def __repr__(self):
        return (f"Customer(id={self.id}, coords={self.coordinates}, "
                f"demand={self.demand}, tw={self.time_window}, "
                f"service_time={self.service_time}, depot={self.is_depot})")