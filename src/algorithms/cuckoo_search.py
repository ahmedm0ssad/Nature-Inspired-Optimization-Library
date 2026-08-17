"""
Cuckoo Search Algorithm for Hyperparameter Optimization

Cuckoo Search is inspired by the brood parasitism behavior of some cuckoo species.
These birds lay their eggs in the nests of other host birds. The algorithm uses
Lévy flights for efficient global search.

Key Features:
- Lévy flights for heavy-tailed random walks
- Greedy selection (only accept better solutions)
- Nest abandonment for diversity (discovery rate)
- Balance between exploration and exploitation

Author: Nature-Inspired Optimization Project
"""

import math
import random
import numpy as np
from copy import deepcopy
from typing import Dict, List, Tuple, Any


class CuckooSearch:
    """
    Cuckoo Search optimization algorithm.
    
    Parameters:
    -----------
    search_space : dict
        Dictionary mapping parameter names to lists of possible values
    evaluate_fn : callable
        Function to evaluate a configuration, returns score (higher is better)
    n_nests : int, default=15
        Number of host nests (population size)
    pa : float, default=0.25
        Probability of alien eggs detection (discovery rate, 0-1)
    alpha : float, default=0.1
        Step size scaling factor
    max_iter : int, default=20
        Maximum number of iterations
    Lambda : float, default=1.5
        Parameter for Lévy flights distribution
    verbose : bool, default=True
        Whether to print progress information
    """
    
    def __init__(self, search_space: Dict[str, List], evaluate_fn: callable,
                 n_nests: int = 15, pa: float = 0.25, alpha: float = 0.1,
                 max_iter: int = 20, Lambda: float = 1.5, verbose: bool = True):
        self.search_space = search_space
        self.evaluate_fn = evaluate_fn
        self.n_nests = n_nests
        self.pa = pa
        self.alpha = alpha
        self.max_iter = max_iter
        self.Lambda = Lambda
        self.verbose = verbose
        
        self.best_nest = None
        self.best_fitness = 0
        self.history = []
    
    def _levy_flight(self) -> float:
        """
        Generate Lévy flight step using Mantegna's algorithm.
        
        Returns:
        --------
        float
            Lévy flight step size
        """
        sigma = (math.gamma(1 + self.Lambda) * math.sin(math.pi * self.Lambda / 2) / 
                 (math.gamma((1 + self.Lambda) / 2) * self.Lambda * 
                  (2**((self.Lambda - 1) / 2))))**(1 / self.Lambda)
        
        u = np.random.normal(0, sigma**2)
        v = np.random.normal(0, 1)
        step = u / (abs(v)**(1 / self.Lambda))
        
        return step
    
    def _get_random_nest(self) -> Dict[str, Any]:
        """
        Create random hyperparameter configuration (nest).
        
        Returns:
        --------
        dict
            Random configuration
        """
        return {key: random.choice(values) for key, values in self.search_space.items()}
    
    def _get_cuckoo_via_levy(self, nest: Dict[str, Any], best_nest: Dict[str, Any]) -> Dict[str, Any]:
        """
        Generate new solution (cuckoo) via Lévy flights.
        
        Parameters:
        -----------
        nest : dict
            Current nest position
        best_nest : dict
            Best nest position
            
        Returns:
        --------
        dict
            New nest position
        """
        new_nest = nest.copy()
        
        # Select random parameter to modify
        param = random.choice(list(self.search_space.keys()))
        
        # Lévy flight: balance between exploration and exploitation
        if random.random() < 0.5:
            # Exploitation: move towards best nest
            new_nest[param] = best_nest[param]
        else:
            # Exploration: Lévy flight to random position
            new_nest[param] = random.choice(self.search_space[param])
        
        return new_nest
    
    def optimize(self) -> Tuple[Dict[str, Any], float, List[float]]:
        """
        Run Cuckoo Search optimization.
        
        Returns:
        --------
        tuple
            (best_nest, best_fitness, history)
        """
        if self.verbose:
            print("=" * 60)
            print("CUCKOO SEARCH OPTIMIZATION")
            print("=" * 60)
            print(f"Number of Nests: {self.n_nests}")
            print(f"Max Iterations: {self.max_iter}")
            print(f"Discovery Rate (pa): {self.pa}")
            print(f"Step Size (alpha): {self.alpha}\n")
        
        # Initialize population of nests
        nests = [self._get_random_nest() for _ in range(self.n_nests)]
        
        # Evaluate initial population
        fitness = [self.evaluate_fn(nest) for nest in nests]
        
        # Find initial best
        best_idx = np.argmax(fitness)
        self.best_nest = deepcopy(nests[best_idx])
        self.best_fitness = fitness[best_idx]
        
        self.history = [self.best_fitness]
        
        if self.verbose:
            print(f"Initial Best Fitness: {self.best_fitness:.4f}")
            print(f"Initial Best Nest: {self.best_nest}\n")
        
        # Main optimization loop
        for iteration in range(1, self.max_iter + 1):
            improvements = 0
            
            # Generate new cuckoos via Lévy flights
            for i in range(self.n_nests):
                # Generate new solution
                new_nest = self._get_cuckoo_via_levy(nests[i], self.best_nest)
                new_fitness = self.evaluate_fn(new_nest)
                
                # Choose a random nest (not necessarily i)
                j = random.randint(0, self.n_nests - 1)
                
                # Replace if new solution is better
                if new_fitness > fitness[j]:
                    nests[j] = deepcopy(new_nest)
                    fitness[j] = new_fitness
                    improvements += 1
                    
                    # Update global best
                    if new_fitness > self.best_fitness:
                        self.best_fitness = new_fitness
                        self.best_nest = deepcopy(new_nest)
                        
                        if self.verbose:
                            print(f"Iter {iteration}: New best! Fitness={self.best_fitness:.4f}")
            
            # Abandon worst nests with probability pa
            n_abandon = int(np.ceil(self.pa * self.n_nests))
            worst_indices = np.argsort(fitness)[:n_abandon]
            
            abandoned_improved = 0
            for idx in worst_indices:
                # Build new nest at random location
                new_nest = self._get_random_nest()
                new_fitness = self.evaluate_fn(new_nest)
                
                # Replace if better
                if new_fitness > fitness[idx]:
                    nests[idx] = new_nest
                    fitness[idx] = new_fitness
                    abandoned_improved += 1
                    
                    # Update global best
                    if new_fitness > self.best_fitness:
                        self.best_fitness = new_fitness
                        self.best_nest = deepcopy(new_nest)
                        
                        if self.verbose:
                            print(f"Iter {iteration}: New best from abandoned! "
                                  f"Fitness={self.best_fitness:.4f}")
            
            self.history.append(self.best_fitness)
            
            # Progress report
            if self.verbose and iteration % 5 == 0:
                avg_fitness = np.mean(fitness)
                print(f"Iter {iteration}: Best={self.best_fitness:.4f}, "
                      f"Avg={avg_fitness:.4f}, Improvements={improvements}, "
                      f"Abandoned={abandoned_improved}")
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"OPTIMIZATION COMPLETE")
            print(f"Final Best Fitness: {self.best_fitness:.4f}")
            print(f"Final Best Nest: {self.best_nest}")
            print(f"Improvement from initial: {(self.best_fitness - self.history[0]):.4f}")
            print("=" * 60)
        
        return self.best_nest, self.best_fitness, self.history
    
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
    
    cs = CuckooSearch(search_space, dummy_evaluate, n_nests=15, max_iter=20)
    best_nest, best_fit, history = cs.optimize()
    
    print(f"\nExample completed successfully!")
