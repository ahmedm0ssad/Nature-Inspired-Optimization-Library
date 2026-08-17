"""
Algorithm package initialization.

This package contains implementations of various nature-inspired optimization algorithms:
- Hill Climbing: Local search with random restarts
- Simulated Annealing: Probabilistic optimization with cooling schedule
- Tabu Search: Memory-based search with tabu list
- Bat Algorithm: Echolocation-inspired metaheuristic
- Cuckoo Search: Brood parasitism with Lévy flights
- Particle Swarm Optimization: Swarm intelligence optimization
"""

from .hill_climbing import HillClimbing
from .simulated_annealing import SimulatedAnnealing
from .tabu_search import TabuSearch
from .bat_algorithm import BatAlgorithm, Bat
from .cuckoo_search import CuckooSearch
from .particle_swarm import ParticleSwarmOptimization, Particle
from .grey_wolf import GreyWolfOptimizer, GreyWolf

__all__ = [
    'HillClimbing',
    'SimulatedAnnealing',
    'TabuSearch',
    'BatAlgorithm',
    'Bat',
    'CuckooSearch',
    'ParticleSwarmOptimization',
    'Particle',
    'GreyWolfOptimizer',
    'GreyWolf'
]

__version__ = '1.0.0'
__author__ = 'Nature-Inspired Optimization Project'
