"""
Visualization Utilities

This module provides functions for creating plots and visualizations
of optimization results.

Author: Nature-Inspired Optimization Project
"""

import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Any, Optional
import os


def plot_convergence(history: List[float], title: str = "Optimization Convergence",
                    xlabel: str = "Iteration", ylabel: str = "Fitness",
                    save_path: Optional[str] = None, show: bool = True,
                    color: str = 'blue', marker: str = 'o') -> None:
    """
    Plot convergence curve for a single algorithm.
    
    Parameters:
    -----------
    history : list
        List of fitness values over iterations
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    color : str, default='blue'
        Line color
    marker : str, default='o'
        Marker style
    """
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(history)), history, f'{color}-{marker}', 
             linewidth=2, markersize=8, label='Fitness')
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_multiple_convergence(histories: Dict[str, List[float]], 
                              title: str = "Algorithm Comparison",
                              xlabel: str = "Iteration", 
                              ylabel: str = "Fitness",
                              save_path: Optional[str] = None,
                              show: bool = True) -> None:
    """
    Plot convergence curves for multiple algorithms on the same plot.
    
    Parameters:
    -----------
    histories : dict
        Dictionary mapping algorithm names to their fitness histories
    title : str
        Plot title
    xlabel, ylabel : str
        Axis labels
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    plt.figure(figsize=(12, 6))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    markers = ['o', 's', '^', 'v', 'd', 'p']
    
    for i, (algo_name, history) in enumerate(histories.items()):
        color = colors[i % len(colors)]
        marker = markers[i % len(markers)]
        plt.plot(range(len(history)), history, 
                f'{color}-{marker}', linewidth=2, markersize=6,
                label=algo_name, alpha=0.8)
    
    plt.xlabel(xlabel, fontsize=12)
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.legend(fontsize=10, loc='best')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_algorithm_comparison_bars(results: Dict[str, float],
                                   title: str = "Algorithm Performance Comparison",
                                   ylabel: str = "Accuracy",
                                   save_path: Optional[str] = None,
                                   show: bool = True) -> None:
    """
    Create bar chart comparing algorithm performances.
    
    Parameters:
    -----------
    results : dict
        Dictionary mapping algorithm names to their best scores
    title : str
        Plot title
    ylabel : str
        Y-axis label
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    algorithms = list(results.keys())
    scores = list(results.values())
    
    plt.figure(figsize=(10, 6))
    colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(algorithms)))
    bars = plt.bar(algorithms, scores, color=colors, alpha=0.8, edgecolor='black')
    
    # Add value labels on bars
    for bar, score in zip(bars, scores):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.4f}', ha='center', va='bottom', fontsize=10)
    
    plt.ylabel(ylabel, fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def plot_parameter_distribution(params_history: List[Dict[str, Any]],
                                param_name: str,
                                title: Optional[str] = None,
                                save_path: Optional[str] = None,
                                show: bool = True) -> None:
    """
    Plot distribution of a specific parameter over optimization iterations.
    
    Parameters:
    -----------
    params_history : list
        List of parameter dictionaries from each iteration
    param_name : str
        Name of parameter to visualize
    title : str, optional
        Plot title
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    values = [p[param_name] for p in params_history if param_name in p]
    
    if not values:
        print(f"No values found for parameter: {param_name}")
        return
    
    plt.figure(figsize=(10, 6))
    
    # Handle None values
    values_clean = [v if v is not None else 0 for v in values]
    
    plt.plot(range(len(values_clean)), values_clean, 'b-o', 
             linewidth=2, markersize=6, alpha=0.7)
    
    if title is None:
        title = f"{param_name} Evolution Over Iterations"
    
    plt.xlabel("Iteration", fontsize=12)
    plt.ylabel(param_name, fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


def create_results_summary_plot(results: Dict[str, Dict[str, Any]],
                               save_path: Optional[str] = None,
                               show: bool = True) -> None:
    """
    Create comprehensive summary plot with multiple subplots.
    
    Parameters:
    -----------
    results : dict
        Dictionary containing results from multiple algorithms
        Each should have 'history' and 'best_score' keys
    save_path : str, optional
        Path to save the figure
    show : bool, default=True
        Whether to display the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Optimization Results Summary', fontsize=16, fontweight='bold')
    
    # Plot 1: Convergence curves
    ax1 = axes[0, 0]
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown']
    for i, (algo_name, data) in enumerate(results.items()):
        if 'history' in data:
            color = colors[i % len(colors)]
            ax1.plot(data['history'], label=algo_name, color=color, linewidth=2)
    ax1.set_xlabel('Iteration')
    ax1.set_ylabel('Fitness')
    ax1.set_title('Convergence Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Best scores comparison
    ax2 = axes[0, 1]
    algo_names = list(results.keys())
    best_scores = [data.get('best_score', 0) for data in results.values()]
    colors_bar = plt.cm.viridis(np.linspace(0.3, 0.9, len(algo_names)))
    bars = ax2.bar(range(len(algo_names)), best_scores, color=colors_bar, alpha=0.8)
    ax2.set_xticks(range(len(algo_names)))
    ax2.set_xticklabels(algo_names, rotation=45, ha='right')
    ax2.set_ylabel('Best Score')
    ax2.set_title('Best Scores Comparison')
    ax2.grid(True, axis='y', alpha=0.3)
    
    # Add value labels
    for bar, score in zip(bars, best_scores):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{score:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Plot 3: Convergence speed (iterations to 90% of best)
    ax3 = axes[1, 0]
    convergence_speeds = []
    for algo_name, data in results.items():
        if 'history' in data and data['history']:
            target = 0.9 * max(data['history'])
            iters = next((i for i, v in enumerate(data['history']) if v >= target), 
                        len(data['history']))
            convergence_speeds.append(iters)
        else:
            convergence_speeds.append(0)
    
    bars = ax3.barh(range(len(algo_names)), convergence_speeds, 
                    color=colors_bar, alpha=0.8)
    ax3.set_yticks(range(len(algo_names)))
    ax3.set_yticklabels(algo_names)
    ax3.set_xlabel('Iterations to 90% of Best')
    ax3.set_title('Convergence Speed')
    ax3.grid(True, axis='x', alpha=0.3)
    
    # Plot 4: Final improvement over initial
    ax4 = axes[1, 1]
    improvements = []
    for algo_name, data in results.items():
        if 'history' in data and len(data['history']) > 1:
            improvement = ((data['history'][-1] - data['history'][0]) / 
                          data['history'][0] * 100) if data['history'][0] != 0 else 0
            improvements.append(improvement)
        else:
            improvements.append(0)
    
    bars = ax4.bar(range(len(algo_names)), improvements, 
                   color=colors_bar, alpha=0.8)
    ax4.set_xticks(range(len(algo_names)))
    ax4.set_xticklabels(algo_names, rotation=45, ha='right')
    ax4.set_ylabel('Improvement (%)')
    ax4.set_title('Improvement from Initial')
    ax4.grid(True, axis='y', alpha=0.3)
    ax4.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Summary plot saved to: {save_path}")
    
    if show:
        plt.show()
    else:
        plt.close()


if __name__ == "__main__":
    print("Visualization Utilities - Example Usage\n")
    print("=" * 60)
    print("Available plotting functions:")
    print("1. plot_convergence() - Single algorithm convergence")
    print("2. plot_multiple_convergence() - Compare multiple algorithms")
    print("3. plot_algorithm_comparison_bars() - Bar chart comparison")
    print("4. plot_parameter_distribution() - Parameter evolution")
    print("5. create_results_summary_plot() - Comprehensive summary")
    print("=" * 60)
