from ortools.constraint_solver import pywrapcp
from typing import List, Tuple


class TimeWindowConstraints:
    """Handles time window constraints for CVRPTW."""

    @staticmethod
    def add_time_window_constraint(
            routing: pywrapcp.RoutingModel,
            manager: pywrapcp.RoutingIndexManager,
            dist_int: List[List[int]],
            service_int: List[int],
            tw_int: List[Tuple[int, int]],
            n: int,
            num_vehicles: int
    ):
        """Add time window constraint to routing model."""
        def time_callback(from_index, to_index):
            from_node = manager.IndexToNode(from_index)
            to_node = manager.IndexToNode(to_index)
            return dist_int[from_node][to_node] + service_int[from_node]

        time_callback_index = routing.RegisterTransitCallback(time_callback)
        horizon = max(tw[1] for tw in tw_int)

        routing.AddDimension(
            time_callback_index,
            horizon,
            horizon,
            False,
            'Time'
        )

        time_dimension = routing.GetDimensionOrDie('Time')

        # Set time windows for each location
        for location_idx in range(n):
            index = manager.NodeToIndex(location_idx)
            time_dimension.CumulVar(index).SetRange(
                tw_int[location_idx][0],
                tw_int[location_idx][1]
            )

        # Set time windows for depot and minimize time variables
        for vehicle_id in range(num_vehicles):
            index = routing.Start(vehicle_id)
            time_dimension.CumulVar(index).SetRange(
                tw_int[0][0],
                tw_int[0][1]
            )
            routing.AddVariableMinimizedByFinalizer(
                time_dimension.CumulVar(routing.Start(vehicle_id))
            )
            routing.AddVariableMinimizedByFinalizer(
                time_dimension.CumulVar(routing.End(vehicle_id))
            )