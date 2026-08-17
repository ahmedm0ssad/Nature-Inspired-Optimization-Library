# Dataset Directory

This directory is for storing datasets used in the optimization experiments.

## IMDB Dataset

### Manual Download
1. Visit: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
2. Download `IMDB Dataset.csv`
3. Place it in this directory

### Automatic Download
Run the following Python code:

```python
from src.utils import download_imdb_dataset
dataset_path = download_imdb_dataset()
```

**Note**: You'll need to have `kagglehub` installed and configured with your Kaggle API credentials.

## Dataset Information

### IMDB Movie Reviews
- **Size**: 50,000 reviews
- **Task**: Binary sentiment classification (positive/negative)
- **Format**: CSV with columns: `review`, `sentiment`
- **Usage**: Hyperparameter tuning for RandomForest classifier

### File Structure
```
data/
├── README.md (this file)
├── IMDB Dataset.csv (download required)
└── .gitkeep
```

## .gitignore
Large dataset files are excluded from git tracking. See `.gitignore` in the project root.
