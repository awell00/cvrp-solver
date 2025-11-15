import math
import random

class SimulatedAnnealingAcceptance:
    def __init__(self, initial_temperature: float = 100.0,
                 cooling_rate: float = 0.995,
                 min_temperature: float = 0.1):
        """
        Simulated Annealing acceptance criterion.

        Args:
            initial_temperature (float): Starting temperature
            cooling_rate (float): Rate of temperature decrease
            min_temperature (float): Minimum temperature threshold
        """
        self.initial_temperature = initial_temperature  # Store initial temperature
        self.temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.min_temperature = min_temperature

    def accept(self, current_solution, new_solution) -> bool:
        """
        Determine if a new solution should be accepted.

        Args:
            current_solution: Current solution
            new_solution: Proposed new solution

        Returns:
            bool: Whether the new solution is accepted
        """
        # Always accept better solutions
        if new_solution.total_distance < current_solution.total_distance:
            return True

        # Calculate acceptance probability for worse solutions
        delta = new_solution.total_distance - current_solution.total_distance
        acceptance_prob = math.exp(-delta / self.temperature)

        return random.random() < acceptance_prob

    def cool_down(self):
        """
        Reduce the temperature according to the cooling rate.
        """
        self.temperature *= self.cooling_rate

    def is_finished(self) -> bool:
        """
        Check if the cooling process is complete.

        Returns:
            bool: Whether the temperature is below the minimum threshold
        """
        return self.temperature < self.min_temperature

    def reset_temperature(self, factor: float = 0.6):
        """Reset temperature to a fraction of initial temperature.

        Args:
            factor: Fraction of initial temperature to reset to (default: 0.6)
        """
        self.temperature = self.initial_temperature * factor