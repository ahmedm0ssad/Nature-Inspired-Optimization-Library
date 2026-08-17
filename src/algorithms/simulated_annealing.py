"""
Simulated Annealing Algorithm for Hyperparameter Optimization

Simulated Annealing is inspired by the annealing process in metallurgy. It uses
a probabilistic acceptance criterion that allows for occasional uphill moves,
helping to escape local optima. The acceptance probability decreases over time
as the "temperature" cools down.

Key Features:
- Probabilistic acceptance of worse solutions (controlled by temperature)
- Temperature decay schedule for gradual exploitation
- Balance between exploration (high temp) and exploitation (low temp)

Author: Nature-Inspired Optimization Project
"""

import random
import numpy as np
from typing import Dict, List, Tuple, Any, Callable


class SimulatedAnnealing:
    """
    Simulated Annealing optimization algorithm.
    
    Parameters:
    -----------
    initial_config : tuple or dict
        Initial configuration to start from
    cost_fn : callable
        Cost function to minimize (lower is better)
    neighbor_fn : callable
        Function that returns list of neighboring configurations
    T : float, default=1.0
        Initial temperature
    alpha : float, default=0.9
        Cooling rate (0 < alpha < 1)
    max_iter : int, default=20
        Maximum number of iterations
    verbose : bool, default=True
        Whether to print progress information
    """
    
    def __init__(self, initial_config: Any, cost_fn: Callable, neighbor_fn: Callable,
                 T: float = 1.0, alpha: float = 0.9, max_iter: int = 20, 
                 verbose: bool = True):
        self.initial_config = initial_config
        self.cost_fn = cost_fn
        self.neighbor_fn = neighbor_fn
        self.T = T
        self.alpha = alpha
        self.max_iter = max_iter
        self.verbose = verbose
        
        self.history = []
    
    def optimize(self) -> List[Tuple[Any, float]]:
        """
        Run simulated annealing optimization.
        
        Returns:
        --------
        list
            List of tuples (configuration, cost) for each iteration
        """
        current = self.initial_config
        current_cost = self.cost_fn(current)
        T = self.T
        
        self.history = [(current, current_cost)]
        
        if self.verbose:
            print("=" * 60)
            print("SIMULATED ANNEALING OPTIMIZATION")
            print("=" * 60)
            print(f"Initial Temperature: {T}")
            print(f"Cooling Rate: {self.alpha}")
            print(f"Max Iterations: {self.max_iter}")
            print(f"Initial Cost: {current_cost:.4f}\n")
        
        for i in range(self.max_iter):
            # Cool down
            T = T * self.alpha
            
            # Get random neighbor
            neighbors = self.neighbor_fn(current)
            if not neighbors:
                if self.verbose:
                    print(f"No neighbors found at iteration {i+1}. Stopping.")
                break
                
            neighbor = random.choice(neighbors)
            neighbor_cost = self.cost_fn(neighbor)
            
            # Calculate acceptance probability
            delta = neighbor_cost - current_cost
            
            if delta < 0:  # Better solution (lower cost)
                accept = True
            else:  # Worse solution - accept with probability
                acceptance_prob = np.exp(-delta / T) if T > 0 else 0
                accept = random.random() < acceptance_prob
            
            if accept:
                current = neighbor
                current_cost = neighbor_cost
            
            self.history.append((current, current_cost))
            
            if self.verbose:
                accuracy = 1 - current_cost
                print(f"Iteration {i+1:2d} | Temp={T:.4f} | "
                      f"Cost={current_cost:.4f} | Accuracy={accuracy:.4f} | "
                      f"Config={current}")
        
        if self.verbose:
            best_idx = min(range(len(self.history)), key=lambda i: self.history[i][1])
            best_config, best_cost = self.history[best_idx]
            print(f"\n{'='*60}")
            print(f"OPTIMIZATION COMPLETE")
            print(f"Best Cost: {best_cost:.4f}")
            print(f"Best Accuracy: {1 - best_cost:.4f}")
            print(f"Best Configuration: {best_config}")
            print(f"Found at iteration: {best_idx}")
            print("=" * 60)
        
        return self.history
    
    def get_best(self) -> Tuple[Any, float]:
        """
        Get the best configuration found during optimization.
        
        Returns:
        --------
        tuple
            Best configuration and its cost
        """
        if not self.history:
            raise ValueError("No optimization has been run yet. Call optimize() first.")
        
        best_idx = min(range(len(self.history)), key=lambda i: self.history[i][1])
        return self.history[best_idx]
    
    def get_history(self) -> List[Tuple[Any, float]]:
        """Return optimization history."""
        return self.history


if __name__ == "__main__":
    # Example usage
    def cost_fn(config):
        """Dummy cost function - minimize (n_estimators, max_depth) difference."""
        n_estimators, max_depth = config
        max_depth = max_depth if max_depth is not None else 10
        cost = abs(n_estimators - 100) / 100 + abs(max_depth - 5) / 10
        return cost
    
    def neighbor_fn(config):
        """Generate neighboring configurations."""
        n_estimators, max_depth = config
        options_n = [50, 100, 200]
        options_d = [3, 5, 7, None]
        neighbors = []
        
        for n in options_n:
            if n != n_estimators:
                neighbors.append((n, max_depth))
        for d in options_d:
            if d != max_depth:
                neighbors.append((n_estimators, d))
        
        return neighbors
    
    initial_config = (100, 5)
    sa = SimulatedAnnealing(initial_config, cost_fn, neighbor_fn, 
                           T=1.0, alpha=0.85, max_iter=15)
    history = sa.optimize()
    best_config, best_cost = sa.get_best()
    
    print(f"\nExample completed successfully!")
