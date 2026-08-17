"""
Quick Start Example: Running a Single Algorithm

This script demonstrates how to quickly run a single optimization algorithm
on the IMDB dataset for RandomForest hyperparameter tuning.

Author: Nature-Inspired Optimization Project
"""

import sys
import os

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.algorithms import HillClimbing
from src.utils import load_imdb_dataset, ModelEvaluator, plot_convergence


def main():
    print("=" * 80)
    print("QUICK START: Hill Climbing Optimization")
    print("=" * 80)
    
    # Step 1: Load dataset
    print("\n[1/4] Loading IMDB dataset...")
    dataset_path = input("Enter path to IMDB CSV file (or press Enter to download): ").strip()
    
    if not dataset_path:
        from src.utils import download_imdb_dataset
        dataset_path = download_imdb_dataset()
    
    X_train, X_val, y_train, y_val, vectorizer = load_imdb_dataset(
        dataset_path, 
        test_size=0.2, 
        max_features=5000
    )
    
    # Step 2: Create evaluator
    print("\n[2/4] Creating model evaluator...")
    evaluator = ModelEvaluator(X_train, X_val, y_train, y_val)
    
    # Step 3: Define search space
    print("\n[3/4] Defining search space...")
    search_space = {
        "n_estimators": [10, 50, 100, 200],
        "max_depth": [3, 5, 10, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4]
    }
    
    print("Search space:")
    for param, values in search_space.items():
        print(f"  {param}: {values}")
    
    # Step 4: Run optimization
    print("\n[4/4] Running Hill Climbing optimization...")
    hc = HillClimbing(
        search_space=search_space,
        evaluate_fn=evaluator.evaluate,
        max_iter=20,
        restarts=3,
        verbose=True
    )
    
    best_params, best_score = hc.optimize()
    
    # Display results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Best Parameters Found:")
    for param, value in best_params.items():
        print(f"  {param}: {value}")
    print(f"\nBest Validation Accuracy: {best_score:.4f}")
    
    # Get evaluation statistics
    stats = evaluator.get_evaluation_stats()
    print(f"\nOptimization Statistics:")
    print(f"  Total Evaluations: {stats['total_evaluations']}")
    print(f"  Total Time: {stats['total_time']:.2f} seconds")
    print(f"  Mean Time per Evaluation: {stats['mean_time']:.2f} seconds")
    
    # Train final model
    print("\n" + "=" * 80)
    print("FINAL MODEL TRAINING")
    print("=" * 80)
    
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, classification_report
    
    final_model = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
    final_model.fit(X_train, y_train)
    
    train_acc = accuracy_score(y_train, final_model.predict(X_train))
    val_acc = accuracy_score(y_val, final_model.predict(X_val))
    
    print(f"Final Training Accuracy:   {train_acc:.4f}")
    print(f"Final Validation Accuracy: {val_acc:.4f}")
    
    # Create results directory if it doesn't exist
    os.makedirs('../results/plots', exist_ok=True)
    
    print("\n" + "=" * 80)
    print("✓ Quick start completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
