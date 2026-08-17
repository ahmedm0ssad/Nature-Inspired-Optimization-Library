"""
Utilities package initialization.

This package contains utility modules for data loading, model evaluation,
and visualization of optimization results.
"""

from .data_loader import (
    load_imdb_dataset,
    create_sample_dataset,
    download_imdb_dataset,
    get_dataset_info
)

from .evaluator import (
    ModelEvaluator,
    evaluate_final_model,
    compare_algorithms
)

from .visualization import (
    plot_convergence,
    plot_multiple_convergence,
    plot_algorithm_comparison_bars,
    plot_parameter_distribution,
    create_results_summary_plot
)

__all__ = [
    # Data loading
    'load_imdb_dataset',
    'create_sample_dataset',
    'download_imdb_dataset',
    'get_dataset_info',
    
    # Evaluation
    'ModelEvaluator',
    'evaluate_final_model',
    'compare_algorithms',
    
    # Visualization
    'plot_convergence',
    'plot_multiple_convergence',
    'plot_algorithm_comparison_bars',
    'plot_parameter_distribution',
    'create_results_summary_plot'
]
