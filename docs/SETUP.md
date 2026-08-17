# Setup and Installation Guide

Complete guide for setting up the Nature-Inspired Optimization project.

## Table of Contents
- [Prerequisites](#prerequisites)
- [Installation Steps](#installation-steps)
- [Dataset Setup](#dataset-setup)
- [Verification](#verification)
- [Troubleshooting](#troubleshooting)

---

## Prerequisites

### System Requirements
- **Operating System**: Windows, Linux, or macOS
- **Python**: Version 3.8 or higher
- **RAM**: Minimum 4GB (8GB recommended)
- **Disk Space**: ~2GB (for datasets and results)

### Required Software
- Python 3.8+
- pip (Python package manager)
- Git (for cloning repository)

### Check Your Python Version
```bash
python --version
# or
python3 --version
```

---

## Installation Steps

### Step 1: Clone the Repository

```bash
# Using HTTPS
git clone https://github.com/yourusername/nature-inspired-optimization.git
cd nature-inspired-optimization

# Or using SSH
git clone git@github.com:yourusername/nature-inspired-optimization.git
cd nature-inspired-optimization
```

### Step 2: Create Virtual Environment (Recommended)

**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**Linux/macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` prefix in your terminal.

### Step 3: Install Dependencies

```bash
# Install all required packages
pip install -r requirements.txt
```

**Package List:**
- numpy (numerical operations)
- pandas (data manipulation)
- scikit-learn (machine learning)
- matplotlib (visualization)
- scipy (scientific computing)
- torch & torchvision (deep learning, for PSO example)
- kagglehub (dataset download)
- jupyter (optional, for notebooks)

### Step 4: Verify Installation

```python
# Run this Python script to verify
python -c "
import numpy
import pandas
import sklearn
import matplotlib
import torch
print('✓ All packages installed successfully!')
"
```

---

## Dataset Setup

### Option 1: Automatic Download (Recommended)

```python
from src.utils import download_imdb_dataset

# Downloads IMDB dataset automatically
dataset_path = download_imdb_dataset()
print(f"Dataset saved to: {dataset_path}")
```

**Note**: Requires Kaggle API credentials.

### Option 2: Manual Download

1. **Visit Kaggle:**
   - Go to: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews
   
2. **Download Dataset:**
   - Click "Download" button
   - Extract `IMDB Dataset.csv`
   
3. **Place in Project:**
   ```
   nature-inspired-optimization/
   └── data/
       └── IMDB Dataset.csv  ← Place here
   ```

### Kaggle API Setup (for automatic download)

1. **Create Kaggle Account:**
   - Sign up at https://www.kaggle.com

2. **Get API Credentials:**
   - Go to Account Settings → API
   - Click "Create New API Token"
   - Download `kaggle.json`

3. **Place Credentials:**
   
   **Windows:**
   ```
   C:\Users\<YourUsername>\.kaggle\kaggle.json
   ```
   
   **Linux/macOS:**
   ```bash
   mkdir -p ~/.kaggle
   mv ~/Downloads/kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

---

## Verification

### Test Algorithm Imports

```python
# test_imports.py
from src.algorithms import (
    HillClimbing,
    SimulatedAnnealing,
    TabuSearch,
    BatAlgorithm,
    CuckooSearch,
    ParticleSwarmOptimization
)

from src.utils import (
    load_imdb_dataset,
    ModelEvaluator,
    plot_convergence
)

print("✓ All algorithms imported successfully!")
```

Run the test:
```bash
python test_imports.py
```

### Run Quick Start Example

```bash
# Navigate to examples directory
cd examples

# Run quick start (may take a few minutes)
python quick_start.py
```

Expected output:
```
============================================================
QUICK START: Hill Climbing Optimization
============================================================
[1/4] Loading IMDB dataset...
[2/4] Creating model evaluator...
[3/4] Defining search space...
[4/4] Running Hill Climbing optimization...
...
✓ Quick start completed successfully!
```

---

## Troubleshooting

### Issue: ModuleNotFoundError

**Error:**
```
ModuleNotFoundError: No module named 'src'
```

**Solution:**
```bash
# Make sure you're in the project root directory
cd path/to/nature-inspired-optimization

# Add src to Python path
export PYTHONPATH="${PYTHONPATH}:${PWD}/src"  # Linux/macOS
set PYTHONPATH=%PYTHONPATH%;%CD%\src          # Windows CMD
$env:PYTHONPATH += ";$PWD\src"                # Windows PowerShell
```

Or run scripts from project root:
```bash
# Instead of:
cd examples
python quick_start.py

# Do:
python examples/quick_start.py
```

### Issue: Kaggle API Not Working

**Error:**
```
Could not find kaggle.json
```

**Solution:**
1. Ensure `kaggle.json` is in correct location
2. Check file permissions (Unix: `chmod 600 ~/.kaggle/kaggle.json`)
3. Use manual download if issues persist

### Issue: Out of Memory

**Error:**
```
MemoryError: Unable to allocate array
```

**Solution:**
```python
# Use sample dataset for testing
from src.utils import create_sample_dataset

X_train, X_val, y_train, y_val = create_sample_dataset(
    X_train, X_val, y_train, y_val,
    sample_fraction=0.1  # Use only 10% of data
)
```

### Issue: Slow Performance

**Solutions:**

1. **Use Sample Data:**
   ```python
   # Use smaller dataset for testing
   sample_fraction = 0.1  # 10% of data
   ```

2. **Reduce Iterations:**
   ```python
   # For faster testing
   max_iter = 5      # Instead of 20
   restarts = 2      # Instead of 3
   ```

3. **Enable Multiprocessing:**
   ```python
   # RandomForest uses all CPU cores
   RandomForestClassifier(..., n_jobs=-1)
   ```

### Issue: torch/CUDA Errors

**Error:**
```
RuntimeError: CUDA out of memory
```

**Solution:**
```python
# Force CPU usage for PyTorch
device = torch.device('cpu')
model.to(device)

# Or reduce batch size
batch_size = 8  # Instead of 32
```

### Issue: Import Errors in Jupyter

**Solution:**
```python
# Add to first cell of notebook
import sys
sys.path.append('..')  # If notebook is in examples/

# Or
sys.path.append('/absolute/path/to/project')
```

---

## Next Steps

After successful installation:

1. **Read Documentation:**
   - [Algorithm Theory](algorithms.md)
   - [Usage Examples](../examples/)

2. **Run Examples:**
   ```bash
   python examples/quick_start.py
   python examples/compare_algorithms.py
   ```

3. **Explore Notebooks:**
   ```bash
   jupyter notebook Nature_inspired_Practice.ipynb
   ```

4. **Customize for Your Use Case:**
   - Modify search spaces
   - Try different datasets
   - Tune algorithm parameters

---

## Getting Help

- **Issues**: Open a GitHub issue
- **Discussions**: Check GitHub Discussions
- **Email**: your.email@example.com

---

## Development Setup (Optional)

For contributors:

```bash
# Install development dependencies
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/

# Format code
black src/ examples/
flake8 src/ examples/
```

---

**Happy Optimizing! 🚀**
