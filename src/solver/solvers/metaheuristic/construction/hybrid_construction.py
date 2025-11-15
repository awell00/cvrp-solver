from typing import Optional
import random
from ....core.solution import Solution
from .solomoni1 import SolomonI1Generator
from .sweep import SweepGenerator


class HybridConstructionGenerator:
    """Hybrid construction heuristic combining Solomon I1 and Sweep algorithms."""

    def __init__(self, seed: Optional[int] = None, num_solutions: int = 5, verbose: bool = True):
        """
        Initialize hybrid construction generator.

        Args:
            seed: Random seed for reproducibility
            num_solutions: Number of solutions to generate and select best from
            verbose: Whether to print progress messages
        """
        self.seed = seed
        self.num_solutions = num_solutions
        self.verbose = verbose

        if seed is not None:
            random.seed(seed)

    def _print(self, *args, **kwargs):
        """Print only if verbose is enabled."""
        if self.verbose:
            print(*args, **kwargs)

    def generate(self, problem) -> Solution:
        """
        Generate best initial solution using multiple construction heuristics.

        Args:
            problem: Problem instance

        Returns:
            Best solution found
        """
        solutions = []

        # Generate solutions using Solomon I1 with different parameters
        solomon_configs = [
            {'randomized': False, 'top_k': 1},
            {'randomized': True, 'top_k': 3},
            {'randomized': True, 'top_k': 5},
        ]

        for config in solomon_configs:
            try:
                generator = SolomonI1Generator(
                    seed=self.seed,
                    randomized=config['randomized'],
                    top_k=config['top_k']
                )
                solution = generator.generate(problem)
                solutions.append(solution)
            except Exception as e:
                self._print(f"Solomon I1 generation failed with config {config}: {e}")

        # Generate solution using Sweep
        try:
            sweep_generator = SweepGenerator()
            sweep_solution = sweep_generator.generate(problem)
            solutions.append(sweep_solution)
        except Exception as e:
            self._print(f"Sweep generation failed: {e}")

        # Generate additional randomized Solomon I1 solutions
        for _ in range(self.num_solutions - len(solutions)):
            try:
                generator = SolomonI1Generator(
                    seed=None,  # Use different random seed
                    randomized=True,
                    top_k=random.randint(2, 5)
                )
                solution = generator.generate(problem)
                solutions.append(solution)
            except Exception as e:
                self._print(f"Additional Solomon I1 generation failed: {e}")

        # Select best solution
        if not solutions:
            raise ValueError("Failed to generate any initial solutions")

        best_solution = min(solutions, key=lambda s: s.total_distance)

        self._print(f"Generated {len(solutions)} initial solutions")
        self._print(f"Best initial solution: {best_solution.total_distance:.2f}")
        self._print(f"Worst initial solution: {max(solutions, key=lambda s: s.total_distance).total_distance:.2f}")

        return best_solution