"""
Particle Swarm Optimization (PSO) for Deep Learning Hyperparameter Tuning

PSO is inspired by the social behavior of bird flocking or fish schooling. Each
particle represents a potential solution and moves through the search space
influenced by its own experience and the swarm's collective knowledge.

Key Features:
- Continuous search space optimization
- Cognitive and social learning components
- Inertia weight for balancing exploration/exploitation
- Suitable for deep learning hyperparameter tuning

Author: Nature-Inspired Optimization Project
"""

import numpy as np
from typing import Dict, List, Tuple, Any, Callable


class Particle:
    """Represents a single particle in the swarm."""
    
    def __init__(self, bounds: List[Tuple[float, float, str]]):
        """
        Initialize particle with random position and velocity.
        
        Parameters:
        -----------
        bounds : list
            List of tuples (min, max, param_type) for each parameter
            param_type can be 'log', 'int', or 'linear'
        """
        self.pos = []
        self.vel = []
        
        for lo, hi, param_type in bounds:
            if param_type == 'log':
                val = 10 ** np.random.uniform(np.log10(lo), np.log10(hi))
            elif param_type == 'int':
                val = np.random.randint(lo, hi + 1)
            else:  # linear
                val = np.random.uniform(lo, hi)
            
            self.pos.append(val)
            self.vel.append(0.0)
        
        self.best_pos = self.pos.copy()
        self.best_score = float('inf')  # Minimize by default


class ParticleSwarmOptimization:
    """
    Particle Swarm Optimization for hyperparameter tuning.
    
    Parameters:
    -----------
    bounds : list
        List of tuples (min, max, param_type) for each parameter
    evaluate_fn : callable
        Function to evaluate particle position, returns score (lower is better for minimization)
    n_particles : int, default=5
        Number of particles in the swarm
    max_iter : int, default=10
        Maximum number of iterations
    w : float, default=0.5
        Inertia weight
    c1 : float, default=1.5
        Cognitive parameter (personal best influence)
    c2 : float, default=1.5
        Social parameter (global best influence)
    minimize : bool, default=True
        Whether to minimize (True) or maximize (False) the objective
    verbose : bool, default=True
        Whether to print progress information
    """
    
    def __init__(self, bounds: List[Tuple[float, float, str]], evaluate_fn: Callable,
                 n_particles: int = 5, max_iter: int = 10, w: float = 0.5,
                 c1: float = 1.5, c2: float = 1.5, minimize: bool = True,
                 verbose: bool = True):
        self.bounds = bounds
        self.evaluate_fn = evaluate_fn
        self.n_particles = n_particles
        self.max_iter = max_iter
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.minimize = minimize
        self.verbose = verbose
        
        self.gbest_pos = None
        self.gbest_score = float('inf') if minimize else float('-inf')
        self.history = []
    
    def _enforce_bounds(self, idx: int, val: float) -> Any:
        """
        Enforce parameter bounds and type constraints.
        
        Parameters:
        -----------
        idx : int
            Parameter index
        val : float
            Value to constrain
            
        Returns:
        --------
        Constrained value with correct type
        """
        lo, hi, param_type = self.bounds[idx]
        
        if param_type == 'int':
            v = int(round(val))
            v = max(lo, min(hi, v))
            return v
        else:  # log or linear
            v = float(val)
            v = max(lo, min(hi, v))
            return v
    
    def optimize(self) -> Tuple[List[Any], float, List[float]]:
        """
        Run PSO optimization.
        
        Returns:
        --------
        tuple
            (best_position, best_score, history)
        """
        if self.verbose:
            print("=" * 60)
            print("PARTICLE SWARM OPTIMIZATION")
            print("=" * 60)
            print(f"Number of Particles: {self.n_particles}")
            print(f"Max Iterations: {self.max_iter}")
            print(f"Inertia Weight (w): {self.w}")
            print(f"Cognitive Parameter (c1): {self.c1}")
            print(f"Social Parameter (c2): {self.c2}")
            print(f"Objective: {'Minimize' if self.minimize else 'Maximize'}\n")
            
            # Print search space
            print("Search Space:")
            param_names = ['learning_rate', 'batch_size', 'weight_decay']
            for i, (lo, hi, ptype) in enumerate(self.bounds):
                name = param_names[i] if i < len(param_names) else f"param_{i}"
                print(f"  {name}: [{lo}, {hi}] ({ptype})")
            print()
        
        # Initialize swarm
        swarm = [Particle(self.bounds) for _ in range(self.n_particles)]
        
        # Main optimization loop
        for iteration in range(self.max_iter):
            if self.verbose:
                print(f"--- Iteration {iteration + 1}/{self.max_iter} ---")
            
            # Evaluate particles
            for i, particle in enumerate(swarm):
                score = self.evaluate_fn(particle.pos)
                
                if self.verbose:
                    print(f"Particle {i+1}: pos={[f'{p:.6f}' if isinstance(p, float) else p for p in particle.pos]} "
                          f"-> score={score:.4f}")
                
                # Update personal best
                is_better = score < particle.best_score if self.minimize else score > particle.best_score
                if is_better:
                    particle.best_score = score
                    particle.best_pos = particle.pos.copy()
                
                # Update global best
                is_global_better = score < self.gbest_score if self.minimize else score > self.gbest_score
                if is_global_better:
                    self.gbest_score = score
                    self.gbest_pos = particle.pos.copy()
                    
                    if self.verbose:
                        print(f"  *** New global best! Score={self.gbest_score:.4f}")
            
            self.history.append(self.gbest_score)
            
            # Update velocities and positions
            for particle in swarm:
                for j in range(len(particle.pos)):
                    r1 = np.random.rand()
                    r2 = np.random.rand()
                    
                    # PSO velocity update
                    cognitive = self.c1 * r1 * (particle.best_pos[j] - particle.pos[j])
                    social = self.c2 * r2 * (self.gbest_pos[j] - particle.pos[j]) if self.gbest_pos else 0
                    
                    particle.vel[j] = self.w * particle.vel[j] + cognitive + social
                    
                    # Position update
                    particle.pos[j] = self._enforce_bounds(j, particle.pos[j] + particle.vel[j])
            
            if self.verbose:
                print(f"Best score so far: {self.gbest_score:.4f}\n")
        
        if self.verbose:
            print(f"{'='*60}")
            print(f"OPTIMIZATION COMPLETE")
            print(f"Best Score: {self.gbest_score:.4f}")
            print(f"Best Position: {self.gbest_pos}")
            print("=" * 60)
        
        return self.gbest_pos, self.gbest_score, self.history
    
    def get_best_params(self, param_names: List[str] = None) -> Dict[str, Any]:
        """
        Get best parameters as a dictionary.
        
        Parameters:
        -----------
        param_names : list, optional
            Names for the parameters
            
        Returns:
        --------
        dict
            Best parameters
        """
        if self.gbest_pos is None:
            raise ValueError("No optimization has been run yet. Call optimize() first.")
        
        if param_names is None:
            param_names = [f"param_{i}" for i in range(len(self.gbest_pos))]
        
        return {name: val for name, val in zip(param_names, self.gbest_pos)}


if __name__ == "__main__":
    # Example usage
    def dummy_evaluate(position):
        """Dummy evaluation function - minimize distance from target."""
        lr, batch_size, wd = position
        # Target: lr=0.001, batch_size=16, wd=1e-5
        loss = abs(np.log10(lr) - np.log10(0.001))
        loss += abs(batch_size - 16) / 16
        loss += abs(np.log10(wd) - np.log10(1e-5))
        return loss
    
    # Define search space
    bounds = [
        (1e-5, 1e-2, 'log'),    # learning_rate
        (8, 32, 'int'),          # batch_size
        (1e-6, 1e-3, 'log')     # weight_decay
    ]
    
    pso = ParticleSwarmOptimization(bounds, dummy_evaluate, 
                                   n_particles=5, max_iter=4, minimize=True)
    best_pos, best_score, history = pso.optimize()
    best_params = pso.get_best_params(['learning_rate', 'batch_size', 'weight_decay'])
    
    print(f"\nBest parameters: {best_params}")
    print(f"Example completed successfully!")
