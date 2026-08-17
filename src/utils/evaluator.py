"""
Model Evaluation Utilities

This module provides functions for evaluating machine learning models
with different hyperparameter configurations.

Author: Nature-Inspired Optimization Project
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from typing import Dict, Any, Tuple
import time


class ModelEvaluator:
    """
    Evaluator for RandomForest models with different hyperparameters.
    
    Parameters:
    -----------
    X_train : numpy.ndarray
        Training feature matrix
    X_val : numpy.ndarray
        Validation feature matrix
    y_train : pandas.Series or numpy.ndarray
        Training labels
    y_val : pandas.Series or numpy.ndarray
        Validation labels
    random_state : int, default=42
        Random seed for reproducibility
    """
    
    def __init__(self, X_train: np.ndarray, X_val: np.ndarray,
                 y_train: Any, y_val: Any, random_state: int = 42):
        self.X_train = X_train
        self.X_val = X_val
        self.y_train = y_train
        self.y_val = y_val
        self.random_state = random_state
        
        self.evaluation_count = 0
        self.evaluation_history = []
    
    def evaluate(self, params: Dict[str, Any], return_model: bool = False) -> float:
        """
        Evaluate RandomForest model with given hyperparameters.
        
        Parameters:
        -----------
        params : dict
            Hyperparameter configuration
        return_model : bool, default=False
            Whether to return the trained model
            
        Returns:
        --------
        float or tuple
            Validation accuracy (and model if return_model=True)
        """
        # Create and train model
        model = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            random_state=self.random_state,
            n_jobs=-1  # Use all CPU cores
        )
        
        start_time = time.time()
        model.fit(self.X_train, self.y_train)
        train_time = time.time() - start_time
        
        # Evaluate
        y_pred = model.predict(self.X_val)
        accuracy = accuracy_score(self.y_val, y_pred)
        
        # Track evaluations
        self.evaluation_count += 1
        self.evaluation_history.append({
            'params': params.copy(),
            'accuracy': accuracy,
            'train_time': train_time
        })
        
        if return_model:
            return accuracy, model
        return accuracy
    
    def evaluate_detailed(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """
        Evaluate model and return detailed metrics.
        
        Parameters:
        -----------
        params : dict
            Hyperparameter configuration
            
        Returns:
        --------
        dict
            Dictionary containing accuracy, train/val scores, and timing
        """
        model = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", None),
            min_samples_split=params.get("min_samples_split", 2),
            min_samples_leaf=params.get("min_samples_leaf", 1),
            random_state=self.random_state,
            n_jobs=-1
        )
        
        start_time = time.time()
        model.fit(self.X_train, self.y_train)
        train_time = time.time() - start_time
        
        # Predictions
        y_train_pred = model.predict(self.X_train)
        y_val_pred = model.predict(self.X_val)
        
        # Metrics
        train_accuracy = accuracy_score(self.y_train, y_train_pred)
        val_accuracy = accuracy_score(self.y_val, y_val_pred)
        
        return {
            'params': params,
            'train_accuracy': train_accuracy,
            'val_accuracy': val_accuracy,
            'train_time': train_time,
            'model': model
        }
    
    def get_evaluation_stats(self) -> Dict[str, Any]:
        """
        Get statistics about evaluations performed.
        
        Returns:
        --------
        dict
            Evaluation statistics
        """
        if not self.evaluation_history:
            return {'total_evaluations': 0}
        
        accuracies = [e['accuracy'] for e in self.evaluation_history]
        times = [e['train_time'] for e in self.evaluation_history]
        
        return {
            'total_evaluations': self.evaluation_count,
            'best_accuracy': max(accuracies),
            'worst_accuracy': min(accuracies),
            'mean_accuracy': np.mean(accuracies),
            'std_accuracy': np.std(accuracies),
            'total_time': sum(times),
            'mean_time': np.mean(times)
        }
    
    def reset_stats(self):
        """Reset evaluation statistics."""
        self.evaluation_count = 0
        self.evaluation_history = []


def evaluate_final_model(model: Any, X_train: np.ndarray, X_val: np.ndarray,
                        y_train: Any, y_val: Any, verbose: bool = True) -> Dict[str, Any]:
    """
    Evaluate a trained model with detailed metrics.
    
    Parameters:
    -----------
    model : sklearn model
        Trained model
    X_train, X_val : numpy.ndarray
        Feature matrices
    y_train, y_val : array-like
        True labels
    verbose : bool, default=True
        Whether to print results
        
    Returns:
    --------
    dict
        Detailed evaluation results
    """
    # Predictions
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    
    # Accuracies
    train_acc = accuracy_score(y_train, y_train_pred)
    val_acc = accuracy_score(y_val, y_val_pred)
    
    # Confusion matrix
    cm = confusion_matrix(y_val, y_val_pred)
    
    results = {
        'train_accuracy': train_acc,
        'val_accuracy': val_acc,
        'confusion_matrix': cm
    }
    
    if verbose:
        print("=" * 60)
        print("FINAL MODEL EVALUATION")
        print("=" * 60)
        print(f"Training Accuracy:   {train_acc:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"\nConfusion Matrix:")
        print(cm)
        print("\nClassification Report:")
        print(classification_report(y_val, y_val_pred, 
                                   target_names=['Negative', 'Positive']))
        print("=" * 60)
    
    return results


def compare_algorithms(results: Dict[str, Dict[str, Any]], verbose: bool = True) -> None:
    """
    Compare results from multiple optimization algorithms.
    
    Parameters:
    -----------
    results : dict
        Dictionary mapping algorithm names to their results
        Each result should contain 'best_score', 'best_params', etc.
    verbose : bool, default=True
        Whether to print comparison table
    """
    if verbose:
        print("\n" + "=" * 80)
        print("ALGORITHM COMPARISON")
        print("=" * 80)
        print(f"{'Algorithm':<25} {'Best Score':<15} {'Time (s)':<15}")
        print("-" * 80)
        
        for algo_name, result in results.items():
            score = result.get('best_score', 0)
            time_taken = result.get('time', 0)
            print(f"{algo_name:<25} {score:<15.4f} {time_taken:<15.2f}")
        
        print("=" * 80)
        
        # Find best algorithm
        best_algo = max(results.items(), key=lambda x: x[1].get('best_score', 0))
        print(f"\nBest Algorithm: {best_algo[0]}")
        print(f"Best Score: {best_algo[1].get('best_score', 0):.4f}")
        print("=" * 80)


if __name__ == "__main__":
    print("Model Evaluator - Example Usage\n")
    print("=" * 60)
    print("1. Create evaluator:")
    print("   evaluator = ModelEvaluator(X_train, X_val, y_train, y_val)")
    print("\n2. Evaluate configuration:")
    print("   params = {'n_estimators': 100, 'max_depth': 5}")
    print("   accuracy = evaluator.evaluate(params)")
    print("\n3. Get detailed evaluation:")
    print("   results = evaluator.evaluate_detailed(params)")
    print("\n4. Get statistics:")
    print("   stats = evaluator.get_evaluation_stats()")
    print("=" * 60)
