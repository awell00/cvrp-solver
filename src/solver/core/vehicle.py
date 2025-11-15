class Vehicle:
    """Represents a vehicle in the VRP problem.

    Attributes:
        capacity: Maximum load capacity of the vehicle
        id: Unique identifier for the vehicle
    """

    def __init__(self, capacity: int, id: int = 0):
        """Initialize a Vehicle instance.

        Args:
            capacity: Maximum load capacity
            id: Unique identifier (default: 0)
        """
        self.capacity = capacity
        self.id = id

    def __repr__(self):
        return f"Vehicle(id={self.id}, capacity={self.capacity})"