import re
import sys
import vrplib
from pathlib import Path
from typing import Optional

from src import utils
from src.solver.io.downloader import SolutionDownloader
from src.solver.io.write import SolutionWriter
from src.solver.solvers.exact.solver import CVRPTWSolver

project_root = utils.project_root
sys.path.insert(0, str(project_root))


class GapCalculator:

    def __init__(self, solve_method : str = "exact", solutions_dir: str = str(project_root / "data" / "solutions" / "optimal")):
        self.solutions_dir = Path(solutions_dir)
        self.solve_method = solve_method
        self.solved_dir = Path(project_root / "data" / "solutions" / ("mip" if solve_method == "exact" else "alns"))

    def calculate_gap(
        self,
        instance_name: str,
        solution_cost: Optional[float] = None,
        optimal_cost: Optional[float] = None
    ) -> dict:
        if optimal_cost is None:
            optimal_cost = self._load_optimal_cost(instance_name)

        if solution_cost is None:
            solution_cost = self._load_solution_cost(instance_name)

        gap_percent = 100 * (solution_cost - optimal_cost) / optimal_cost

        return {
            'optimal_cost': optimal_cost,
            'solution_cost': solution_cost,
            'gap_percent': gap_percent,
            'is_better': solution_cost <= optimal_cost
        }

    def _load_optimal_cost(self, instance_name: str) -> float:
        name = instance_name.replace('.vrp', '').replace('.sol', '')
        solution_path = self.solutions_dir / f"{name}.sol"

        if not solution_path.exists():
            solution_downloader = SolutionDownloader()
            solution_path = solution_downloader.download_optimal_solution(instance_name)

            if not solution_path.exists():
                raise FileNotFoundError(
                    f"Optimal solution not found: {solution_path}\n"
                )

        solution = vrplib.read_solution(str(solution_path))
        return float(solution['cost'])

    def _load_solution_cost(self, instance_name: str) -> float:
        solution_path = self.solved_dir
        if self.solve_method != "exact":
            run_dirs = [d for d in solution_path.iterdir() if d.is_dir() and d.name.startswith(f"{instance_name}_RUN_")]
            if not run_dirs:
                raise FileNotFoundError(f"No RUN directory found for instance {instance_name}")

            # Trouve le RUN avec le numéro le plus élevé
            last_run_dir = max(run_dirs, key=lambda x: int(re.search(r"RUN_([0-9]*)", x.name).group(1)))
            solution_path = last_run_dir

            solution_files = [str(path) for path in solution_path.iterdir()]
            print(solution_files)


            last_sol = max(solution_files,
                           key=lambda x : int(re.search(r"ITER_([0-9]*)_IMPROVEMENT", x).group(1))
                           )

            solution_path = Path(last_sol)

        if solution_path.exists():
            solution = vrplib.read_solution(str(solution_path))
            return float(solution['cost'])

        if self.solve_method == "exact":
            return self._solve_exact(instance_name)
        raise FileNotFoundError(
            f"No metaheuristic solution file found for instance {instance_name}"
        )


    def print_comparison(
        self,
        instance_name: str,
        solution_cost: Optional[float] = None,
        optimal_cost: Optional[float] = None
    ):
        result = self.calculate_gap(instance_name, solution_cost, optimal_cost)

        print(f"\n{'─' * 60}")
        print(f"Instance: {instance_name}")
        print(f"{'─' * 60}")
        print(f"Solution cost      : {result['solution_cost']:>12.2f}")
        print(f"Optimal/best known : {result['optimal_cost']:>12.2f}")
        print(f"Gap                : {result['gap_percent']:>11.2f}%")
        print(f"{'─' * 60}")

        if result['is_better']:
            status = "IMPROVEMENT: Solution better than known optimal"
        elif result['gap_percent'] < 0.01:
            status = "OPTIMAL: Solution matches the optimal"
        elif result['gap_percent'] < 5:
            status = "EXCELLENT: Gap < 5%"
        elif result['gap_percent'] < 10:
            status = "ACCEPTABLE: Gap < 10%"
        else:
            status = f"SUBOPTIMAL: Gap = {result['gap_percent']:.2f}%"

        print(f"Status: {status}")
        print(f"{'─' * 60}\n")

    def _solve_exact(self, instance_name):

        solver = CVRPTWSolver(time_limit=120)
        solution, cost, is_optimal = solver.solve(instance_name)

        if solution:
            writer = SolutionWriter()
            output_path = writer.write_solution(
                solution=solution,
                cost=cost,
                name=instance_name
            )

            if not output_path.exists():
                raise FileNotFoundError(
                    f"Optimal solution not found: {output_path}\n"
                    f"Use SolutionDownloader to download it first."
                )
            print(f"Solution saved to: {output_path}")
            return float(vrplib.read_solution(str(output_path))['cost'])

        raise Exception(
            "No solution found"
        )

    # def _solve_meta(self, instance_name):