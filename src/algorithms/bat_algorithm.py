"""
Bat Algorithm for Hyperparameter Optimization

Bat Algorithm is inspired by the echolocation behavior of microbats. Bats use
sonar to detect prey, avoid obstacles, and locate roosting positions in the dark.

Key Features:
- Frequency-based position updates
- Loudness and pulse rate for balancing exploration/exploitation
- Local search around best solution (random walk)
- Population-based global search

Author: Nature-Inspired Optimization Project
"""

import numpy as np
import random
from copy import deepcopy
from typing import Dict, List, Tuple, Any


class Bat:
    """Represents a single bat solution in the swarm."""
    
    def __init__(self, search_space: Dict[str, List]):
        """
        Initialize bat with random position.
        
        Parameters:
        -----------
        search_space : dict
            Dictionary mapping parameter names to possible values
        """
        self.position = {key: random.choice(values) for key, values in search_space.items()}
        self.velocity = {key: 0 for key in search_space.keys()}
        self.fitness = 0
        self.frequency = 0


class BatAlgorithm:
    """
    Bat Algorithm optimization for hyperparameter tuning.
    
    Parameters:
    -----------
    search_space : dict
        Dictionary mapping parameter names to lists of possible values
    evaluate_fn : callable
        Function to evaluate a configuration, returns score (higher is better)
    n_bats : int, default=10
        Population size (number of bats)
    max_iter : int, default=15
        Maximum number of iterations
    loudness : float, default=0.5
        Initial loudness (controls local search intensity, 0-1)
    pulse_rate : float, default=0.5
        Initial pulse rate (controls exploration vs exploitation, 0-1)
    fmin : float, default=0
        Minimum frequency
    fmax : float, default=2
        Maximum frequency
    verbose : bool, default=True
        Whether to print progress information
    """
    
    def __init__(self, search_space: Dict[str, List], evaluate_fn: callable,
                 n_bats: int = 10, max_iter: int = 15, loudness: float = 0.5,
                 pulse_rate: float = 0.5, fmin: float = 0, fmax: float = 2,
                 verbose: bool = True):
        self.search_space = search_space
        self.evaluate_fn = evaluate_fn
        self.n_bats = n_bats
        self.max_iter = max_iter
        self.loudness = loudness
        self.pulse_rate = pulse_rate
        self.fmin = fmin
        self.fmax = fmax
        self.verbose = verbose
        
        self.best_position = None
        self.best_fitness = 0
        self.history = []
    
    def _random_walk(self, best_position: Dict[str, Any], loudness: float) -> Dict[str, Any]:
        """
        Perform local search around best solution.
        
        Parameters:
        -----------
        best_position : dict
            Current best position
        loudness : float
            Controls intensity of local search
            
        Returns:
        --------
        dict
            New position after random walk
        """
        new_position = best_position.copy()
        
        # Random walk with probability based on loudness
        if random.random() < loudness:
            param = random.choice(list(self.search_space.keys()))
            new_position[param] = random.choice(self.search_space[param])
        
        return new_position
    
    def _update_bat_position(self, bat: Bat, best_bat: Bat) -> Bat:
        """
        Update bat position using frequency and velocity.
        
        Parameters:
        -----------
        bat : Bat
            Bat to update
        best_bat : Bat
            Current best bat
            
        Returns:
        --------
        Bat
            Updated bat
        """
        # Update frequency
        bat.frequency = self.fmin + (self.fmax - self.fmin) * random.random()
        
        # Update velocity and position for each parameter (discrete update)
        for param in self.search_space.keys():
            # Move towards best with probability proportional to frequency
            if random.random() < bat.frequency:
                bat.position[param] = best_bat.position[param]
            else:
                # Random exploration
                if random.random() < 0.3:
                    bat.position[param] = random.choice(self.search_space[param])
        
        return bat
    
    def optimize(self) -> Tuple[Dict[str, Any], float, List[float]]:
        """
        Run Bat Algorithm optimization.
        
        Returns:
        --------
        tuple
            (best_position, best_fitness, history)
        """
        if self.verbose:
            print("=" * 60)
            print("BAT ALGORITHM OPTIMIZATION")
            print("=" * 60)
            print(f"Number of Bats: {self.n_bats}")
            print(f"Max Iterations: {self.max_iter}")
            print(f"Initial Loudness: {self.loudness}")
            print(f"Initial Pulse Rate: {self.pulse_rate}")
            print(f"Frequency Range: [{self.fmin}, {self.fmax}]\n")
        
        # Initialize bat population
        bats = [Bat(self.search_space) for _ in range(self.n_bats)]
        
        # Evaluate initial population
        for bat in bats:
            bat.fitness = self.evaluate_fn(bat.position)
        
        # Find best bat
        best_bat = max(bats, key=lambda b: b.fitness)
        self.best_fitness = best_bat.fitness
        self.best_position = deepcopy(best_bat.position)
        
        self.history = [self.best_fitness]
        
        if self.verbose:
            print(f"Initial Best Fitness: {self.best_fitness:.4f}")
            print(f"Initial Best Position: {self.best_position}\n")
        
        # Main optimization loop
        loudness = self.loudness
        pulse_rate = self.pulse_rate
        
        for iteration in range(1, self.max_iter + 1):
            for i, bat in enumerate(bats):
                # Update frequency and position
                bat = self._update_bat_position(bat, best_bat)
                
                # Local search around best solution
                if random.random() > pulse_rate:
                    bat.position = self._random_walk(self.best_position, loudness)
                
                # Evaluate new position
                new_fitness = self.evaluate_fn(bat.position)
                
                # Accept new solution if better (or with probability based on loudness)
                if new_fitness > bat.fitness and random.random() < loudness:
                    bat.fitness = new_fitness
                    
                    # Update global best
                    if new_fitness > self.best_fitness:
                        self.best_fitness = new_fitness
                        self.best_position = deepcopy(bat.position)
                        best_bat = bat
                        
                        if self.verbose:
                            print(f"Iter {iteration}: New best! Fitness={self.best_fitness:.4f}")
            
            self.history.append(self.best_fitness)
            
            # Decrease loudness and increase pulse rate (shift to exploitation)
            loudness *= 0.9
            pulse_rate = min(1.0, pulse_rate * 1.1)
            
            if self.verbose and iteration % 5 == 0:
                print(f"Iter {iteration}: Best={self.best_fitness:.4f}, "
                      f"Loudness={loudness:.3f}, Pulse={pulse_rate:.3f}")
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"OPTIMIZATION COMPLETE")
            print(f"Final Best Fitness: {self.best_fitness:.4f}")
            print(f"Final Best Position: {self.best_position}")
            print("=" * 60)
        
        return self.best_position, self.best_fitness, self.history
    
    def get_history(self) -> List[float]:
        """Return optimization history."""
        return self.history


if __name__ == "__main__":
    # Example usage
    def dummy_evaluate(params):
        """Dummy evaluation function for testing."""
        score = params['n_estimators'] / 200 + (params['max_depth'] or 10) / 10
        return score
    
    search_space = {
        "n_estimators": [10, 50, 100, 200],
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    }
    
    bat_alg = BatAlgorithm(search_space, dummy_evaluate, n_bats=10, max_iter=15)
    best_pos, best_fit, history = bat_alg.optimize()
    
    print(f"\nExample completed successfully!")
