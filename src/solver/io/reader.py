from pathlib import Path

import numpy as np
import vrplib

from ..core.customer import Customer
from ..core.problem import Problem
from ..core.vehicle import Vehicle


class BaseReader:
    """Base class for reading VRP instance files."""

    @staticmethod
    def _compute_distance_matrix(coords: np.ndarray) -> np.ndarray:
        """Compute Euclidean distance matrix from coordinates.

        Args:
            coords: Array of (x, y) coordinates

        Returns:
            Distance matrix rounded to 1 decimal place
        """
        diff = coords[:, None, :] - coords[None, :, :]
        return np.round(np.linalg.norm(diff, axis=2), 1)

    def _create_problem(self, instance: dict, name: str) -> Problem:
        """Create a Problem instance from parsed data.

        Args:
            instance: Dictionary containing instance data
            name: Name of the problem instance

        Returns:
            Problem object with customers, vehicles, and distance matrix
        """
        capacity = int(instance['capacity'])

        customers = []
        num_nodes = len(instance['node_coord'])
        default_tw = [(0, 999999)] * num_nodes
        default_service = [0] * num_nodes

        time_windows = instance.get('time_window', default_tw)
        service_times = instance.get('service_time', default_service)
        demands = instance['demand']

        for i, (x, y) in enumerate(instance['node_coord']):
            tw = time_windows[i]
            service_time = service_times[i]

            customer = Customer(
                id=i,
                coordinates=(float(x), float(y)),
                demand=int(demands[i]),
                time_window=(int(tw[0]), int(tw[1])),
                service_time=int(service_time),
                is_depot=(i == 0)
            )
            customers.append(customer)

        n_vehicles = instance.get('vehicles', 25)
        vehicles = [
            Vehicle(capacity=capacity, id=i) for i in range(n_vehicles)
        ]

        coords = np.array([c.coordinates for c in customers])
        distance_matrix = self._compute_distance_matrix(coords)

        # Convert to numpy arrays and lists for Problem attributes
        demands_array = np.array(demands, dtype=int)
        service_times_array = np.array(service_times, dtype=int)
        time_windows_list = [(int(tw[0]), int(tw[1])) for tw in time_windows]

        return Problem(
            name=name,
            customers=customers,
            vehicles=vehicles,
            distance_matrix=distance_matrix,
            demands=demands_array,
            service_time=service_times_array,
            time_windows=time_windows_list,
            capacity=capacity
        )


class SolomonReader(BaseReader):
    """Reader for Solomon format VRP instances."""

    def read(self, filepath: str) -> Problem:
        """Read a Solomon format instance file.

        Args:
            filepath: Path to the Solomon instance file

        Returns:
            Problem object
        """
        instance = vrplib.read_instance(filepath, instance_format='solomon')
        name = instance.get('name', Path(filepath).stem)
        return self._create_problem(instance, name)

    def convert_to_vrplib(self, solomon_filepath: str, name: str) -> Path:
        """Convert Solomon format to VRPLib format.

        Args:
            solomon_filepath: Path to Solomon instance file
            name: Name for the output file

        Returns:
            Path to the converted VRPLib file
        """
        problem = self.read(solomon_filepath)

        output_dir = Path(solomon_filepath).parent.parent / "vrplib"
        output_dir.mkdir(parents=True, exist_ok=True)
        vrplib_filepath = output_dir / f"{name}.vrp"

        with open(vrplib_filepath, 'w') as f:
            f.write(f"NAME : {name}\n")
            f.write("TYPE : CVRPTW\n")
            f.write("EDGE_WEIGHT_TYPE : EUC_2D\n")
            f.write(f"CAPACITY : {problem.vehicles[0].capacity}\n\n")

            f.write("NODE_COORD_SECTION\n")
            for customer in problem.customers:
                x, y = customer.coordinates
                f.write(f"{customer.id + 1} {x} {y}\n")

            f.write("\nDEMAND_SECTION\n")
            for customer in problem.customers:
                f.write(f"{customer.id + 1} {customer.demand}\n")

            f.write("\nTIME_WINDOW_SECTION\n")
            for customer in problem.customers:
                tw_start, tw_end = customer.time_window
                f.write(f"{customer.id + 1} {tw_start} {tw_end}\n")

            f.write("\nSERVICE_TIME_SECTION\n")
            for customer in problem.customers:
                f.write(f"{customer.id + 1} {customer.service_time}\n")

            f.write("\nDEPOT_SECTION\n1\n-1\nEOF\n")

        return vrplib_filepath


class VrplibReader(BaseReader):
    """Reader for VRPLib format instances."""

    def read(self, filepath: str) -> Problem:
        """Read a VRPLib format instance file.

        Args:
            filepath: Path to the VRPLib instance file

        Returns:
            Problem object
        """
        instance = vrplib.read_instance(filepath)
        name = instance.get('name', Path(filepath).stem)
        return self._create_problem(instance, name)