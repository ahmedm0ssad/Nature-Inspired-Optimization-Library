"""
Compare All Algorithms

This script runs all 7 nature-inspired optimization algorithms on the same
problem and compares their performance.

Author: Nature-Inspired Optimization Project
"""

import sys
import os
import time

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.algorithms import (
    HillClimbing, SimulatedAnnealing, TabuSearch,
    BatAlgorithm, CuckooSearch, GreyWolfOptimizer
)
from src.utils import (
    load_imdb_dataset, create_sample_dataset, ModelEvaluator,
    plot_multiple_convergence, plot_algorithm_comparison_bars,
    create_results_summary_plot
)


def create_sa_wrappers(search_space, evaluator):
    """Create cost and neighbor functions for Simulated Annealing."""
    import random
    
    def cost_fn(config):
        n_estimators, max_depth = config
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_split": 5,
            "min_samples_leaf": 2
        }
        return 1 - evaluator.evaluate(params)  # Convert to cost
    
    def neighbor_fn(config):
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
    
    return cost_fn, neighbor_fn


def main():
    print("=" * 80)
    print("ALGORITHM COMPARISON BENCHMARK")
    print("=" * 80)
    
    # Configuration
    USE_SAMPLE_DATA = True  # Set to False for full dataset (slower)
    SAMPLE_FRACTION = 0.1   # Use 10% of data for faster testing
    
    # Load dataset
    print("\n[1/3] Loading IMDB dataset...")
    dataset_path = input("Enter path to IMDB CSV (or press Enter for default): ").strip()
    
    if not dataset_path or not os.path.exists(dataset_path):
        # Try common locations
        possible_paths = [
            'data/IMDB Dataset.csv',
            '../data/IMDB Dataset.csv',
        ]
        for path in possible_paths:
            if os.path.exists(path):
                dataset_path = path
                break
        
        if not dataset_path or not os.path.exists(dataset_path):
            print("Dataset not found. Please download it first.")
            return
    
    X_train, X_val, y_train, y_val, vectorizer = load_imdb_dataset(dataset_path)
    
    # Use sample for faster comparison
    if USE_SAMPLE_DATA:
        print(f"\nUsing {SAMPLE_FRACTION*100}% sample for faster comparison...")
        X_train, X_val, y_train, y_val = create_sample_dataset(
            X_train, X_val, y_train, y_val, 
            sample_fraction=SAMPLE_FRACTION
        )
    
    # Create evaluator
    print("\n[2/3] Setting up evaluation framework...")
    evaluator = ModelEvaluator(X_train, X_val, y_train, y_val)
    
    # Define search space
    search_space = {
        "n_estimators": [10, 50, 100, 200],
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    }
    
    # Store results
    results = {}
    
    # [3/3] Run all algorithms
    print("\n[3/3] Running optimization algorithms...")
    print("=" * 80)
    
    # 1. Hill Climbing
    print("\n1. Running Hill Climbing...")
    start_time = time.time()
    hc = HillClimbing(search_space, evaluator.evaluate, max_iter=10, restarts=2)
    best_params, best_score = hc.optimize()
    elapsed = time.time() - start_time
    
    results['Hill Climbing'] = {
        'best_score': best_score,
        'best_params': best_params,
        'time': elapsed,
        'history': [h['score'] for h in hc.get_history()]
    }
    
    # 2. Simulated Annealing
    print("\n2. Running Simulated Annealing...")
    evaluator.reset_stats()
    start_time = time.time()
    
    cost_fn, neighbor_fn = create_sa_wrappers(search_space, evaluator)
    sa = SimulatedAnnealing((100, 5), cost_fn, neighbor_fn, T=1.0, alpha=0.85, max_iter=15)
    sa_history = sa.optimize()
    best_config, best_cost = sa.get_best()
    elapsed = time.time() - start_time
    
    results['Simulated Annealing'] = {
        'best_score': 1 - best_cost,  # Convert back to accuracy
        'best_params': {'n_estimators': best_config[0], 'max_depth': best_config[1]},
        'time': elapsed,
        'history': [1 - c for _, c in sa_history]
    }
    
    # 3. Tabu Search
    print("\n3. Running Tabu Search...")
    evaluator.reset_stats()
    start_time = time.time()
    
    initial_config = {
        "n_estimators": 100,
        "max_depth": 5,
        "min_samples_split": 5,
        "min_samples_leaf": 2
    }
    
    ts = TabuSearch(search_space, evaluator.evaluate, initial_config,
                   max_iter=15, neighborhood_size=4, tabu_tenure=2)
    best_config, best_score = ts.optimize()
    elapsed = time.time() - start_time
    
    results['Tabu Search'] = {
        'best_score': best_score,
        'best_params': best_config,
        'time': elapsed,
        'history': [h['score'] for h in ts.get_history()]
    }
    
    # 4. Bat Algorithm
    print("\n4. Running Bat Algorithm...")
    evaluator.reset_stats()
    start_time = time.time()
    
    bat = BatAlgorithm(search_space, evaluator.evaluate, n_bats=8, max_iter=12)
    best_pos, best_fit, bat_history = bat.optimize()
    elapsed = time.time() - start_time
    
    results['Bat Algorithm'] = {
        'best_score': best_fit,
        'best_params': best_pos,
        'time': elapsed,
        'history': bat_history
    }
    
    # 5. Cuckoo Search
    print("\n5. Running Cuckoo Search...")
    evaluator.reset_stats()
    start_time = time.time()
    
    cs = CuckooSearch(search_space, evaluator.evaluate, n_nests=12, max_iter=15, pa=0.25)
    best_nest, best_fitness, cs_history = cs.optimize()
    elapsed = time.time() - start_time
    
    results['Cuckoo Search'] = {
        'best_score': best_fitness,
        'best_params': best_nest,
        'time': elapsed,
        'history': cs_history
    }
    
    # 6. Grey Wolf Optimizer
    print("\n6. Running Grey Wolf Optimizer...")
    evaluator.reset_stats()
    start_time = time.time()
    
    gwo = GreyWolfOptimizer(search_space, evaluator.evaluate, n_wolves=10, max_iter=15)
    best_position, best_fitness, gwo_history = gwo.optimize()
    elapsed = time.time() - start_time
    
    results['Grey Wolf Optimizer'] = {
        'best_score': best_fitness,
        'best_params': best_position,
        'time': elapsed,
        'history': gwo_history
    }
    
    # Display comparison
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)
    print(f"{'Algorithm':<25} {'Best Score':<15} {'Time (s)':<15} {'Evals':<10}")
    print("-" * 80)
    
    for algo_name, data in results.items():
        print(f"{algo_name:<25} {data['best_score']:<15.4f} "
              f"{data['time']:<15.2f} {len(data['history']):<10}")
    
    print("=" * 80)
    
    # Find best algorithm
    best_algo = max(results.items(), key=lambda x: x[1]['best_score'])
    print(f"\n🏆 Best Algorithm: {best_algo[0]}")
    print(f"   Score: {best_algo[1]['best_score']:.4f}")
    print(f"   Time: {best_algo[1]['time']:.2f} seconds")
    
    # Create visualizations
    print("\n" + "=" * 80)
    print("GENERATING VISUALIZATIONS")
    print("=" * 80)
    
    os.makedirs('../results/plots', exist_ok=True)
    
    # Convergence comparison
    histories = {name: data['history'] for name, data in results.items()}
    plot_multiple_convergence(
        histories,
        title="Algorithm Convergence Comparison",
        save_path='../results/plots/convergence_comparison.png',
        show=False
    )
    print("✓ Saved: convergence_comparison.png")
    
    # Best scores bar chart
    scores = {name: data['best_score'] for name, data in results.items()}
    plot_algorithm_comparison_bars(
        scores,
        title="Best Accuracy Comparison",
        save_path='../results/plots/accuracy_comparison.png',
        show=False
    )
    print("✓ Saved: accuracy_comparison.png")
    
    # Summary plot
    create_results_summary_plot(
        results,
        save_path='../results/plots/summary_plot.png',
        show=False
    )
    print("✓ Saved: summary_plot.png")
    
    print("\n" + "=" * 80)
    print("✓ Comparison completed successfully!")
    print("✓ Results saved to: results/plots/")
    print("=" * 80)


if __name__ == "__main__":
    main()
