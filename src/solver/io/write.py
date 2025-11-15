import sys
from pathlib import Path
from typing import Dict, List, Union

import vrplib

from ..core.solution import Solution

project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))

class SolutionWriter:
    """Write VRP solutions to files using vrplib format."""

    def __init__(self, base_dir: str = str(project_root / "data" / "solutions"), type: str = "mip", verbose: bool = True):
        """Initialize the solution writer.

        Args:
            base_dir: Base directory for storing solutions
            type: Subdirectory type (e.g., "mip", "alns")
            verbose: Whether to print progress messages
        """
        self.base_dir = Path(base_dir)
        self.output_dir = self.base_dir / type
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.verbose = verbose

    def _print(self, *args, **kwargs):
        """Print only if verbose is enabled."""
        if self.verbose:
            print(*args, **kwargs)

    def write_solution(
        self,
        solution: Union[Solution, Dict[int, List[int]]],
        cost: float,
        name: str,
        output_dir: Path = None,
    ) -> Path:
        """Write solution to .sol file using vrplib format.

        Args:
            solution: Solution object or dict {vehicle_id: [customers]}
            cost: Total cost/distance
            name: Name of the solution file (without extension)
            output_dir: Optional custom output directory

        Returns:
            Path to the written solution file
        """
        if output_dir is None:
            output_dir = self.output_dir

        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"{name}.sol"

        if isinstance(solution, Solution):
            routes = [
                route.customers
                for route in solution.routes.values()
                if route.customers
            ]
            cost = solution.total_distance
        else:
            routes = [route for route in solution.values() if route]

        solution_data = {"Cost": round(cost, 1)}

        vrplib.write_solution(str(output_path), routes, solution_data)
        self._print(f"Solution written to {output_path}")

        return output_path

    def write_multiple_solutions(
        self,
        solutions: Dict[str, tuple[Union[Solution, Dict[int, List[int]]], float]],
        output_dir: Path = None,
    ) -> List[Path]:
        """Write multiple solutions to files.

        Args:
            solutions: Dict mapping names to (solution, cost) tuples
            output_dir: Optional custom output directory

        Returns:
            List of paths to written solution files
        """
        written_files = []

        for name, (solution, cost) in solutions.items():
            output_path = self.write_solution(
                solution, cost, name, output_dir
            )
            written_files.append(output_path)

        return written_files