"""
Grey Wolf Optimizer Example

Demonstrates GWO on IMDB dataset for RandomForest hyperparameter tuning.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.algorithms import GreyWolfOptimizer
from src.utils import load_imdb_dataset, create_sample_dataset, ModelEvaluator, plot_convergence


def main():
    print("=" * 80)
    print("GREY WOLF OPTIMIZER EXAMPLE")
    print("=" * 80)
    
    # Load dataset
    print("\n[1/4] Loading IMDB dataset...")
    dataset_path = input("Enter path to IMDB CSV (or press Enter to skip): ").strip()
    
    if not dataset_path or not os.path.exists(dataset_path):
        print("Trying default locations...")
        # Try common locations
        possible_paths = [
            'data/IMDB Dataset.csv',
            '../data/IMDB Dataset.csv',
        ]
        for path in possible_paths:
            if os.path.exists(path):
                dataset_path = path
                print(f"Found dataset at: {path}")
                break
    
    if not dataset_path or not os.path.exists(dataset_path):
        print("\nDataset not found. Please download it first or provide the correct path.")
        print("You can download from: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
        return
    
    X_train, X_val, y_train, y_val, _ = load_imdb_dataset(dataset_path)
    
    # Use sample for faster demonstration
    print("\nCreating sample dataset (10% of data) for faster demonstration...")
    X_train, X_val, y_train, y_val = create_sample_dataset(
        X_train, X_val, y_train, y_val, sample_fraction=0.1
    )
    
    # Create evaluator
    print("\n[2/4] Creating model evaluator...")
    evaluator = ModelEvaluator(X_train, X_val, y_train, y_val)
    
    # Define search space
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
    
    # Run Grey Wolf Optimizer
    print("\n[4/4] Running Grey Wolf Optimizer...")
    gwo = GreyWolfOptimizer(
        search_space=search_space,
        evaluate_fn=evaluator.evaluate,
        n_wolves=10,
        max_iter=15,
        verbose=True
    )
    
    best_position, best_fitness, history = gwo.optimize()
    
    # Display results
    print("\n" + "=" * 80)
    print("RESULTS")
    print("=" * 80)
    print(f"Best Fitness (Alpha Wolf): {best_fitness:.4f}")
    print(f"\nBest Parameters:")
    for param, value in best_position.items():
        print(f"  {param}: {value}")
    
    # Show pack hierarchy
    print("\n" + "=" * 80)
    print("PACK HIERARCHY")
    print("=" * 80)
    leaders = gwo.get_leaders()
    for rank in ['alpha', 'beta', 'delta']:
        position, fitness = leaders[rank]
        print(f"\n{rank.upper()} Wolf:")
        print(f"  Fitness: {fitness:.4f}")
        print(f"  Parameters: {position}")
    
    # Get evaluation statistics
    stats = evaluator.get_evaluation_stats()
    print("\n" + "=" * 80)
    print("OPTIMIZATION STATISTICS")
    print("=" * 80)
    print(f"Total Evaluations: {stats['total_evaluations']}")
    print(f"Total Time: {stats['total_time']:.2f} seconds")
    print(f"Mean Time per Evaluation: {stats['mean_time']:.2f} seconds")
    print(f"Best Accuracy: {stats['best_accuracy']:.4f}")
    
    # Train final model with best parameters
    print("\n" + "=" * 80)
    print("FINAL MODEL TRAINING")
    print("=" * 80)
    
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score
    
    # Note: Using full dataset for final model
    print("Training final model on FULL dataset (this may take a moment)...")
    
    # Reload full dataset
    X_train_full, X_val_full, y_train_full, y_val_full, _ = load_imdb_dataset(dataset_path)
    
    final_model = RandomForestClassifier(**best_position, random_state=42, n_jobs=-1)
    final_model.fit(X_train_full, y_train_full)
    
    train_acc = accuracy_score(y_train_full, final_model.predict(X_train_full))
    val_acc = accuracy_score(y_val_full, final_model.predict(X_val_full))
    
    print(f"\nFinal Training Accuracy:   {train_acc:.4f}")
    print(f"Final Validation Accuracy: {val_acc:.4f}")
    
    # Visualization
    print("\n" + "=" * 80)
    print("VISUALIZATION")
    print("=" * 80)
    
    os.makedirs('../results/plots', exist_ok=True)
    
    plot_convergence(
        history,
        title="Grey Wolf Optimizer Convergence",
        color='gray',
        marker='o',
        save_path='../results/plots/grey_wolf_convergence.png',
        show=False
    )
    
    print("✓ Plot saved: results/plots/grey_wolf_convergence.png")
    
    print("\n" + "=" * 80)
    print("✓ Grey Wolf Optimizer example completed successfully!")
    print("=" * 80)


if __name__ == "__main__":
    main()
