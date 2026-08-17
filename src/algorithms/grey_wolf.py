"""
Grey Wolf Optimizer (GWO) for Hyperparameter Optimization

Grey Wolf Optimizer is inspired by the leadership hierarchy and hunting mechanism
of grey wolves in nature. The algorithm mimics the hunting behavior where alpha,
beta, and delta wolves lead the hunt, and omega wolves follow.

Key Features:
- Social hierarchy (alpha, beta, delta, omega wolves)
- Encircling prey mechanism
- Hunting strategy with position updates
- Adaptive parameters for exploration/exploitation balance

Author: Nature-Inspired Optimization Project
"""

import numpy as np
import random
from copy import deepcopy
from typing import Dict, List, Tuple, Any


class GreyWolf:
    """Represents a single grey wolf in the pack."""
    
    def __init__(self, search_space: Dict[str, List]):
        """
        Initialize wolf with random position.
        
        Parameters:
        -----------
        search_space : dict
            Dictionary mapping parameter names to possible values
        """
        self.position = {key: random.choice(values) for key, values in search_space.items()}
        self.fitness = 0


class GreyWolfOptimizer:
    """
    Grey Wolf Optimizer for hyperparameter tuning.
    
    The algorithm simulates the leadership hierarchy and hunting mechanism of grey wolves:
    - Alpha (α): Best solution (leader)
    - Beta (β): Second best solution
    - Delta (δ): Third best solution
    - Omega (ω): Remaining solutions (followers)
    
    Parameters:
    -----------
    search_space : dict
        Dictionary mapping parameter names to lists of possible values
    evaluate_fn : callable
        Function to evaluate a configuration, returns score (higher is better)
    n_wolves : int, default=10
        Number of wolves in the pack (population size)
    max_iter : int, default=20
        Maximum number of iterations
    a_max : float, default=2.0
        Maximum value of 'a' parameter (controls exploration)
    verbose : bool, default=True
        Whether to print progress information
    """
    
    def __init__(self, search_space: Dict[str, List], evaluate_fn: callable,
                 n_wolves: int = 10, max_iter: int = 20, a_max: float = 2.0,
                 verbose: bool = True):
        self.search_space = search_space
        self.evaluate_fn = evaluate_fn
        self.n_wolves = n_wolves
        self.max_iter = max_iter
        self.a_max = a_max
        self.verbose = verbose
        
        # Leaders (top 3 wolves)
        self.alpha_wolf = None  # Best solution
        self.beta_wolf = None   # Second best
        self.delta_wolf = None  # Third best
        
        self.best_fitness = 0
        self.history = []
    
    def _update_position(self, wolf: GreyWolf, a: float) -> Dict[str, Any]:
        """
        Update wolf position based on alpha, beta, and delta positions.
        
        The position update mimics the hunting behavior where wolves update
        their positions based on the top 3 wolves (alpha, beta, delta).
        
        Parameters:
        -----------
        wolf : GreyWolf
            Wolf to update
        a : float
            Parameter that decreases linearly from 2 to 0
            
        Returns:
        --------
        dict
            New position for the wolf
        """
        new_position = {}
        
        for param in self.search_space.keys():
            # Calculate positions relative to alpha, beta, delta
            positions = []
            
            for leader in [self.alpha_wolf, self.beta_wolf, self.delta_wolf]:
                if leader is not None:
                    # Calculate A and C coefficients
                    r1 = random.random()
                    r2 = random.random()
                    
                    A = 2 * a * r1 - a  # Eq. 3.3
                    C = 2 * r2          # Eq. 3.4
                    
                    # Get indices in search space
                    values = self.search_space[param]
                    
                    if wolf.position[param] in values and leader.position[param] in values:
                        wolf_idx = values.index(wolf.position[param])
                        leader_idx = values.index(leader.position[param])
                        
                        # Calculate D (distance) - Eq. 3.5
                        D = abs(C * leader_idx - wolf_idx)
                        
                        # Calculate new position - Eq. 3.6
                        new_idx = leader_idx - A * D
                        
                        # Clamp to valid range
                        new_idx = int(round(new_idx))
                        new_idx = max(0, min(len(values) - 1, new_idx))
                        
                        positions.append(values[new_idx])
                    else:
                        positions.append(leader.position[param])
            
            # Average position from alpha, beta, delta (Eq. 3.7)
            if positions:
                # For discrete values, use majority voting
                new_position[param] = max(set(positions), key=positions.count)
            else:
                new_position[param] = wolf.position[param]
        
        return new_position
    
    def optimize(self) -> Tuple[Dict[str, Any], float, List[float]]:
        """
        Run Grey Wolf Optimizer.
        
        Returns:
        --------
        tuple
            (best_position, best_fitness, history)
        """
        if self.verbose:
            print("=" * 60)
            print("GREY WOLF OPTIMIZER")
            print("=" * 60)
            print(f"Pack Size: {self.n_wolves} wolves")
            print(f"Max Iterations: {self.max_iter}")
            print(f"Initial 'a' parameter: {self.a_max}")
            print("\nHierarchy: Alpha (best) → Beta (2nd) → Delta (3rd) → Omega (rest)")
            print()
        
        # Initialize wolf pack
        wolves = [GreyWolf(self.search_space) for _ in range(self.n_wolves)]
        
        # Evaluate initial population
        for wolf in wolves:
            wolf.fitness = self.evaluate_fn(wolf.position)
        
        # Sort wolves by fitness (descending)
        wolves.sort(key=lambda w: w.fitness, reverse=True)
        
        # Initialize leaders
        self.alpha_wolf = wolves[0]  # Best
        self.beta_wolf = wolves[1] if len(wolves) > 1 else wolves[0]
        self.delta_wolf = wolves[2] if len(wolves) > 2 else wolves[0]
        
        self.best_fitness = self.alpha_wolf.fitness
        self.history = [self.best_fitness]
        
        if self.verbose:
            print(f"Initial Best Fitness (Alpha): {self.best_fitness:.4f}")
            print(f"Initial Alpha Position: {self.alpha_wolf.position}\n")
        
        # Main optimization loop
        for iteration in range(1, self.max_iter + 1):
            # Linearly decrease 'a' from 2 to 0
            a = self.a_max - iteration * (self.a_max / self.max_iter)
            
            # Update each wolf's position
            for i, wolf in enumerate(wolves):
                # Skip the leaders (they guide the hunt)
                if wolf in [self.alpha_wolf, self.beta_wolf, self.delta_wolf]:
                    continue
                
                # Update position based on alpha, beta, delta
                new_position = self._update_position(wolf, a)
                
                # Evaluate new position
                new_fitness = self.evaluate_fn(new_position)
                
                # Accept if better (greedy)
                if new_fitness > wolf.fitness:
                    wolf.position = new_position
                    wolf.fitness = new_fitness
            
            # Re-evaluate and update leaders
            wolves.sort(key=lambda w: w.fitness, reverse=True)
            
            # Update alpha, beta, delta
            prev_best = self.best_fitness
            
            self.alpha_wolf = wolves[0]
            self.beta_wolf = wolves[1] if len(wolves) > 1 else wolves[0]
            self.delta_wolf = wolves[2] if len(wolves) > 2 else wolves[0]
            
            self.best_fitness = self.alpha_wolf.fitness
            self.history.append(self.best_fitness)
            
            # Print progress
            if self.verbose:
                if self.best_fitness > prev_best:
                    print(f"Iter {iteration}: New Alpha! Fitness={self.best_fitness:.4f} (a={a:.3f})")
                elif iteration % 5 == 0:
                    print(f"Iter {iteration}: Alpha={self.best_fitness:.4f}, "
                          f"Beta={self.beta_wolf.fitness:.4f}, "
                          f"Delta={self.delta_wolf.fitness:.4f} (a={a:.3f})")
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"OPTIMIZATION COMPLETE")
            print(f"Final Alpha Fitness: {self.best_fitness:.4f}")
            print(f"Final Alpha Position: {self.alpha_wolf.position}")
            print(f"Improvement: {(self.best_fitness - self.history[0]):.4f}")
            print("=" * 60)
        
        return self.alpha_wolf.position, self.best_fitness, self.history
    
    def get_history(self) -> List[float]:
        """Return optimization history."""
        return self.history
    
    def get_leaders(self) -> Dict[str, Tuple[Dict[str, Any], float]]:
        """
        Get current pack leaders.
        
        Returns:
        --------
        dict
            Dictionary with alpha, beta, delta wolves and their fitness
        """
        return {
            'alpha': (self.alpha_wolf.position, self.alpha_wolf.fitness),
            'beta': (self.beta_wolf.position, self.beta_wolf.fitness),
            'delta': (self.delta_wolf.position, self.delta_wolf.fitness)
        }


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
    
    print("Grey Wolf Optimizer - Example Run\n")
    
    gwo = GreyWolfOptimizer(
        search_space=search_space,
        evaluate_fn=dummy_evaluate,
        n_wolves=10,
        max_iter=15,
        verbose=True
    )
    
    best_pos, best_fit, history = gwo.optimize()
    
    # Show leaders
    print("\n" + "=" * 60)
    print("PACK HIERARCHY")
    print("=" * 60)
    leaders = gwo.get_leaders()
    for rank, (position, fitness) in leaders.items():
        print(f"{rank.upper()}: Fitness={fitness:.4f}, Position={position}")
    
    print(f"\n✓ Example completed successfully!")
