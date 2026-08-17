"""
Data Loading and Preprocessing Utilities

This module provides functions for loading and preprocessing datasets used
in the optimization experiments, including IMDB sentiment analysis dataset.

Author: Nature-Inspired Optimization Project
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import Tuple, Optional
import os


def load_imdb_dataset(data_path: str, test_size: float = 0.2, 
                     max_features: int = 5000, random_state: int = 42) -> Tuple:
    """
    Load and preprocess IMDB movie reviews dataset.
    
    Parameters:
    -----------
    data_path : str
        Path to the IMDB CSV file
    test_size : float, default=0.2
        Proportion of dataset to include in validation split
    max_features : int, default=5000
        Maximum number of TF-IDF features
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns:
    --------
    tuple
        (X_train, X_val, y_train, y_val, vectorizer)
        - X_train: Training feature matrix (numpy array)
        - X_val: Validation feature matrix (numpy array)
        - y_train: Training labels (pandas Series)
        - y_val: Validation labels (pandas Series)
        - vectorizer: Fitted TfidfVectorizer object
    """
    print(f"Loading IMDB dataset from: {data_path}")
    
    # Load dataset
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at: {data_path}")
    
    data = pd.read_csv(data_path)
    print(f"Loaded {len(data)} reviews")
    
    # Prepare data
    X = data['review']
    y = data['sentiment'].apply(lambda x: 1 if x == 'positive' else 0)
    
    # Split dataset
    X_train_text, X_val_text, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    print(f"Train size: {len(X_train_text)}, Validation size: {len(X_val_text)}")
    
    # TF-IDF transformation
    print(f"Applying TF-IDF vectorization (max_features={max_features})...")
    vectorizer = TfidfVectorizer(max_features=max_features)
    X_train = vectorizer.fit_transform(X_train_text).toarray()
    X_val = vectorizer.transform(X_val_text).toarray()
    
    print(f"Feature matrix shape: {X_train.shape}")
    print("Dataset loaded successfully!\n")
    
    return X_train, X_val, y_train, y_val, vectorizer


def create_sample_dataset(X_train: np.ndarray, X_val: np.ndarray, 
                         y_train: pd.Series, y_val: pd.Series,
                         sample_fraction: float = 0.1, 
                         random_state: int = 42) -> Tuple:
    """
    Create a smaller sample dataset for faster experimentation.
    
    Parameters:
    -----------
    X_train : numpy.ndarray
        Training features
    X_val : numpy.ndarray
        Validation features
    y_train : pandas.Series
        Training labels
    y_val : pandas.Series
        Validation labels
    sample_fraction : float, default=0.1
        Fraction of data to sample (0-1)
    random_state : int, default=42
        Random seed for reproducibility
        
    Returns:
    --------
    tuple
        (X_train_sample, X_val_sample, y_train_sample, y_val_sample)
    """
    np.random.seed(random_state)
    
    # Calculate sample sizes
    train_sample_size = int(len(X_train) * sample_fraction)
    val_sample_size = int(len(X_val) * sample_fraction)
    
    # Sample indices
    train_indices = np.random.choice(len(X_train), train_sample_size, replace=False)
    val_indices = np.random.choice(len(X_val), val_sample_size, replace=False)
    
    # Create samples
    X_train_sample = X_train[train_indices]
    y_train_sample = y_train.iloc[train_indices]
    X_val_sample = X_val[val_indices]
    y_val_sample = y_val.iloc[val_indices]
    
    print(f"Created sample dataset:")
    print(f"  Train: {len(X_train_sample)} samples ({sample_fraction*100:.1f}% of {len(X_train)})")
    print(f"  Val: {len(X_val_sample)} samples ({sample_fraction*100:.1f}% of {len(X_val)})")
    
    return X_train_sample, X_val_sample, y_train_sample, y_val_sample


def download_imdb_dataset(output_dir: str = './data') -> str:
    """
    Download IMDB dataset using kagglehub.
    
    Parameters:
    -----------
    output_dir : str, default='./data'
        Directory to store the dataset
        
    Returns:
    --------
    str
        Path to the downloaded dataset
    """
    try:
        import kagglehub
        
        print("Downloading IMDB dataset from Kaggle...")
        path = kagglehub.dataset_download("lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
        print(f"Dataset downloaded to: {path}")
        
        # Find CSV file
        import glob
        csv_files = glob.glob(os.path.join(path, "*.csv"))
        
        if csv_files:
            return csv_files[0]
        else:
            raise FileNotFoundError("No CSV file found in downloaded dataset")
            
    except ImportError:
        print("Error: kagglehub not installed. Install it with: pip install kagglehub")
        raise
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nAlternative: Download manually from:")
        print("https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews")
        raise


def get_dataset_info(X_train: np.ndarray, X_val: np.ndarray, 
                    y_train: pd.Series, y_val: pd.Series) -> dict:
    """
    Get summary information about the dataset.
    
    Parameters:
    -----------
    X_train, X_val : numpy.ndarray
        Feature matrices
    y_train, y_val : pandas.Series
        Labels
        
    Returns:
    --------
    dict
        Dataset statistics
    """
    info = {
        'train_samples': len(X_train),
        'val_samples': len(X_val),
        'n_features': X_train.shape[1],
        'train_positive': sum(y_train == 1),
        'train_negative': sum(y_train == 0),
        'val_positive': sum(y_val == 1),
        'val_negative': sum(y_val == 0),
    }
    
    return info


if __name__ == "__main__":
    # Example usage
    print("Data Loader Utilities - Example Usage\n")
    print("=" * 60)
    print("To use these utilities:")
    print("1. Download IMDB dataset:")
    print("   path = download_imdb_dataset()")
    print("\n2. Load and preprocess:")
    print("   X_train, X_val, y_train, y_val, vectorizer = load_imdb_dataset(path)")
    print("\n3. Create sample for fast experiments:")
    print("   X_train_s, X_val_s, y_train_s, y_val_s = create_sample_dataset(")
    print("       X_train, X_val, y_train, y_val, sample_fraction=0.1)")
    print("=" * 60)
