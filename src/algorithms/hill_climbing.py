"""
Hill Climbing Algorithm for Hyperparameter Optimization

Hill Climbing is a local search optimization algorithm that iteratively moves
towards increasing values (hill climbing) by exploring neighboring solutions.
It uses random restarts to escape local optima.

Key Features:
- Local search with greedy neighbor selection
- Random restart mechanism for exploring multiple starting points
- Terminates when no better neighbor is found (local optimum)

Author: Nature-Inspired Optimization Project
"""

import random
from typing import Dict, List, Tuple, Any


class HillClimbing:
    """
    Hill Climbing optimization algorithm with random restarts.
    
    Parameters:
    -----------
    search_space : dict
        Dictionary mapping parameter names to lists of possible values
    evaluate_fn : callable
        Function to evaluate a configuration, returns fitness score (higher is better)
    max_iter : int, default=10
        Maximum iterations per restart
    restarts : int, default=3
        Number of random restarts
    verbose : bool, default=True
        Whether to print progress information
    """
    
    def __init__(self, search_space: Dict[str, List], evaluate_fn: callable, 
                 max_iter: int = 10, restarts: int = 3, verbose: bool = True):
        self.search_space = search_space
        self.evaluate_fn = evaluate_fn
        self.max_iter = max_iter
        self.restarts = restarts
        self.verbose = verbose
        
        self.best_params = None
        self.best_score = 0
        self.history = []
    
    def get_random_params(self) -> Dict[str, Any]:
        """Generate random hyperparameter configuration."""
        return {key: random.choice(values) for key, values in self.search_space.items()}
    
    def get_neighbors(self, params: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Generate all neighboring configurations by changing one parameter at a time.
        
        Parameters:
        -----------
        params : dict
            Current parameter configuration
            
        Returns:
        --------
        list
            List of neighboring configurations
        """
        neighbors = []
        for key in self.search_space.keys():
            for val in self.search_space[key]:
                if val != params[key]:
                    neighbor = params.copy()
                    neighbor[key] = val
                    neighbors.append(neighbor)
        return neighbors
    
    def optimize(self) -> Tuple[Dict[str, Any], float]:
        """
        Run hill climbing optimization with random restarts.
        
        Returns:
        --------
        tuple
            Best parameters found and their score
        """
        best_global = None
        best_global_score = 0
        
        if self.verbose:
            print("=" * 60)
            print("HILL CLIMBING OPTIMIZATION")
            print("=" * 60)
            print(f"Max iterations per restart: {self.max_iter}")
            print(f"Number of restarts: {self.restarts}\n")
        
        for r in range(self.restarts):
            # Random restart
            current = self.get_random_params()
            current_score = self.evaluate_fn(current)
            
            for i in range(self.max_iter):
                # Generate and evaluate all neighbors
                neighbors = self.get_neighbors(current)
                neighbor_scores = [(n, self.evaluate_fn(n)) for n in neighbors]
                
                # Select best neighbor
                best_neighbor, best_neighbor_score = max(neighbor_scores, key=lambda x: x[1])
                
                # Move to neighbor if better
                if best_neighbor_score > current_score:
                    current = best_neighbor
                    current_score = best_neighbor_score
                else:
                    # Local optimum reached
                    break
            
            # Update global best
            if current_score > best_global_score:
                best_global = current
                best_global_score = current_score
            
            self.history.append({
                'restart': r + 1,
                'params': current,
                'score': current_score
            })
            
            if self.verbose:
                print(f"Restart {r+1}/{self.restarts}: Score={current_score:.4f}, Config={current}")
        
        self.best_params = best_global
        self.best_score = best_global_score
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"OPTIMIZATION COMPLETE")
            print(f"Best Score: {best_global_score:.4f}")
            print(f"Best Parameters: {best_global}")
            print("=" * 60)
        
        return best_global, best_global_score
    
    def get_history(self) -> List[Dict]:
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
    }
    
    hc = HillClimbing(search_space, dummy_evaluate, max_iter=20, restarts=3)
    best_params, best_score = hc.optimize()
    
    print(f"\nExample completed successfully!")
