"""
Nature-Inspired Optimization Package

A comprehensive collection of nature-inspired optimization algorithms
for hyperparameter tuning and machine learning applications.
"""

from .algorithms import (
    HillClimbing,
    SimulatedAnnealing,
    TabuSearch,
    BatAlgorithm,
    CuckooSearch,
    ParticleSwarmOptimization
)

from .utils import (
    load_imdb_dataset,
    ModelEvaluator,
    plot_convergence,
    plot_multiple_convergence
)

__version__ = '1.0.0'
__author__ = 'Nature-Inspired Optimization Project'

__all__ = [
    'HillClimbing',
    'SimulatedAnnealing',
    'TabuSearch',
    'BatAlgorithm',
    'CuckooSearch',
    'ParticleSwarmOptimization',
    'load_imdb_dataset',
    'ModelEvaluator',
    'plot_convergence',
    'plot_multiple_convergence'
]
