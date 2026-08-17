"""
Tabu Search Algorithm for Hyperparameter Optimization

Tabu Search is a metaheuristic that guides local search procedures to explore
the solution space beyond local optimality. It uses memory structures (tabu list)
to avoid cycling back to recently visited solutions.

Key Features:
- Tabu list to prevent revisiting recent solutions
- Aspiration criteria to override tabu restrictions
- Neighborhood exploration with best admissible move
- Short-term memory for diversification

Author: Nature-Inspired Optimization Project
"""

import random
import numpy as np
from collections import deque
from typing import Dict, List, Tuple, Any


class TabuSearch:
    """
    Tabu Search optimization algorithm.
    
    Parameters:
    -----------
    search_space : dict
        Dictionary mapping parameter names to lists of possible values
    evaluate_fn : callable
        Function to evaluate a configuration, returns score (higher is better)
    initial_config : dict, optional
        Initial configuration (if None, starts random)
    max_iter : int, default=25
        Maximum number of iterations
    neighborhood_size : int, default=6
        Number of neighbors to generate per iteration
    tabu_tenure : int, default=2
        Number of iterations a move stays in tabu list
    aspiration : bool, default=True
        Whether to use aspiration criteria
    verbose : bool, default=True
        Whether to print progress information
    """
    
    def __init__(self, search_space: Dict[str, List], evaluate_fn: callable,
                 initial_config: Dict[str, Any] = None, max_iter: int = 25,
                 neighborhood_size: int = 6, tabu_tenure: int = 2,
                 aspiration: bool = True, verbose: bool = True):
        self.search_space = search_space
        self.evaluate_fn = evaluate_fn
        self.initial_config = initial_config or self._random_config()
        self.max_iter = max_iter
        self.neighborhood_size = neighborhood_size
        self.tabu_tenure = tabu_tenure
        self.aspiration = aspiration
        self.verbose = verbose
        
        self.best_config = None
        self.best_score = 0
        self.history = []
    
    def _random_config(self) -> Dict[str, Any]:
        """Generate random configuration."""
        return {key: random.choice(values) for key, values in self.search_space.items()}
    
    def _config_key(self, config: Dict[str, Any]) -> Tuple:
        """Convert configuration to hashable key."""
        return tuple(sorted(config.items()))
    
    def _random_neighbor(self, config: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
        """
        Generate random neighbor by changing one parameter.
        
        Returns:
        --------
        tuple
            (neighbor_config, changed_parameter)
        """
        key_to_change = random.choice(list(self.search_space.keys()))
        possible_values = self.search_space[key_to_change]
        new_value = random.choice(possible_values)
        
        neighbor = config.copy()
        neighbor[key_to_change] = new_value
        
        return neighbor, key_to_change
    
    def optimize(self) -> Tuple[Dict[str, Any], float]:
        """
        Run Tabu Search optimization.
        
        Returns:
        --------
        tuple
            Best configuration and its score
        """
        current = self.initial_config.copy()
        current_score = self.evaluate_fn(current)
        
        self.best_config = current.copy()
        self.best_score = current_score
        
        # Initialize tabu list with bounded size
        tabu = deque(maxlen=self.tabu_tenure)
        tabu.append(self._config_key(current))
        
        self.history = [{
            'iteration': 0,
            'config': current.copy(),
            'score': current_score,
            'tabu_size': len(tabu),
            'note': 'Initial'
        }]
        
        if self.verbose:
            print("=" * 60)
            print("TABU SEARCH OPTIMIZATION")
            print("=" * 60)
            print(f"Max Iterations: {self.max_iter}")
            print(f"Neighborhood Size: {self.neighborhood_size}")
            print(f"Tabu Tenure: {self.tabu_tenure}")
            print(f"Aspiration: {self.aspiration}")
            print(f"\nInitial Score: {current_score:.4f}")
            print(f"Initial Config: {current}\n")
        
        for t in range(1, self.max_iter + 1):
            # Generate neighborhood
            candidates = []
            tried_keys = set()
            attempts = 0
            
            while len(candidates) < self.neighborhood_size and attempts < self.neighborhood_size * 4:
                neighbor, changed = self._random_neighbor(current)
                key = self._config_key(neighbor)
                
                if key in tried_keys:
                    attempts += 1
                    continue
                
                tried_keys.add(key)
                score = self.evaluate_fn(neighbor)
                candidates.append((neighbor, score, changed))
                attempts += 1
            
            # Sort candidates by score (descending)
            candidates.sort(key=lambda x: x[1], reverse=True)
            
            # Select best admissible move (consider tabu and aspiration)
            chosen = None
            for neighbor, score, changed in candidates:
                key = self._config_key(neighbor)
                
                # Check if move is admissible
                if key not in tabu:
                    chosen = (neighbor, score, changed)
                    break
                elif self.aspiration and score > self.best_score:
                    # Aspiration criteria: accept tabu move if it's the best so far
                    chosen = (neighbor, score, changed)
                    break
            
            # If all moves are tabu and no aspiration, take best anyway
            if chosen is None:
                chosen = candidates[0]
            
            neighbor, neighbor_score, changed = chosen
            current = neighbor
            current_score = neighbor_score
            
            # Add to tabu list
            tabu.append(self._config_key(current))
            
            # Update best
            if current_score > self.best_score:
                self.best_config = current.copy()
                self.best_score = current_score
            
            # Record history
            self.history.append({
                'iteration': t,
                'config': current.copy(),
                'score': current_score,
                'changed': changed,
                'tabu_size': len(tabu),
                'note': f'Changed {changed}'
            })
            
            if self.verbose:
                print(f"Iter {t:2d} | Score={current_score:.4f} | "
                      f"Best={self.best_score:.4f} | Changed={changed} | "
                      f"Tabu={len(tabu)}")
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"OPTIMIZATION COMPLETE")
            print(f"Best Score: {self.best_score:.4f}")
            print(f"Best Configuration: {self.best_config}")
            print("=" * 60)
        
        return self.best_config, self.best_score
    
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
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    }
    
    initial_config = {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_split": 5,
        "min_samples_leaf": 2
    }
    
    ts = TabuSearch(search_space, dummy_evaluate, initial_config,
                    max_iter=10, neighborhood_size=3, tabu_tenure=2)
    best_config, best_score = ts.optimize()
    
    print(f"\nExample completed successfully!")
