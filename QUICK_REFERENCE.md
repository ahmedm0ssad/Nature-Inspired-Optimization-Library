# 🎯 Quick Reference Guide

## 📦 Installation

```powershell
# Clone repository
git clone https://github.com/yourusername/nature-inspired-optimization.git
cd nature-inspired-optimization

# Create virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### Run Single Algorithm
```python
from src.algorithms import HillClimbing
from src.utils import load_imdb_dataset, ModelEvaluator

# Load data
X_train, X_val, y_train, y_val, _ = load_imdb_dataset('data/IMDB Dataset.csv')

# Create evaluator
evaluator = ModelEvaluator(X_train, X_val, y_train, y_val)

# Define search space
search_space = {
    "n_estimators": [10, 50, 100, 200],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# Optimize
hc = HillClimbing(search_space, evaluator.evaluate, max_iter=20, restarts=3)
best_params, best_score = hc.optimize()
```

## 📊 All Algorithms

| Algorithm | Class Name | Import |
|-----------|-----------|---------|
| Hill Climbing | `HillClimbing` | `from src.algorithms import HillClimbing` |
| Simulated Annealing | `SimulatedAnnealing` | `from src.algorithms import SimulatedAnnealing` |
| Tabu Search | `TabuSearch` | `from src.algorithms import TabuSearch` |
| Bat Algorithm | `BatAlgorithm` | `from src.algorithms import BatAlgorithm` |
| Cuckoo Search | `CuckooSearch` | `from src.algorithms import CuckooSearch` |
| PSO | `ParticleSwarmOptimization` | `from src.algorithms import ParticleSwarmOptimization` |

## 🛠️ Common Parameters

### Hill Climbing
```python
HillClimbing(
    search_space=search_space,
    evaluate_fn=evaluator.evaluate,
    max_iter=20,        # Iterations per restart
    restarts=3,         # Number of restarts
    verbose=True
)
```

### Simulated Annealing
```python
SimulatedAnnealing(
    initial_config=(100, 5),
    cost_fn=cost_function,
    neighbor_fn=neighbor_function,
    T=1.0,              # Initial temperature
    alpha=0.9,          # Cooling rate
    max_iter=20,
    verbose=True
)
```

### Tabu Search
```python
TabuSearch(
    search_space=search_space,
    evaluate_fn=evaluator.evaluate,
    initial_config=initial_config,
    max_iter=25,
    neighborhood_size=6,
    tabu_tenure=2,      # Tabu list size
    aspiration=True,
    verbose=True
)
```

### Bat Algorithm
```python
BatAlgorithm(
    search_space=search_space,
    evaluate_fn=evaluator.evaluate,
    n_bats=10,          # Population size
    max_iter=15,
    loudness=0.5,
    pulse_rate=0.5,
    fmin=0,
    fmax=2,
    verbose=True
)
```

### Cuckoo Search
```python
CuckooSearch(
    search_space=search_space,
    evaluate_fn=evaluator.evaluate,
    n_nests=15,         # Population size
    pa=0.25,            # Discovery rate
    alpha=0.1,
    max_iter=20,
    verbose=True
)
```

### Particle Swarm Optimization
```python
ParticleSwarmOptimization(
    bounds=bounds,      # [(min, max, type), ...]
    evaluate_fn=evaluate_function,
    n_particles=5,
    max_iter=10,
    w=0.5,              # Inertia weight
    c1=1.5,             # Cognitive parameter
    c2=1.5,             # Social parameter
    minimize=True,
    verbose=True
)
```

## 📈 Visualization

### Single Algorithm
```python
from src.utils import plot_convergence

plot_convergence(
    history=algorithm.get_history(),
    title="Algorithm Convergence",
    save_path="results/plots/convergence.png"
)
```

### Multiple Algorithms
```python
from src.utils import plot_multiple_convergence

histories = {
    'Hill Climbing': hc_history,
    'Bat Algorithm': bat_history,
    'Cuckoo Search': cs_history
}

plot_multiple_convergence(
    histories,
    title="Algorithm Comparison",
    save_path="results/plots/comparison.png"
)
```

### Bar Chart
```python
from src.utils import plot_algorithm_comparison_bars

results = {
    'Hill Climbing': 0.8542,
    'Bat Algorithm': 0.8635,
    'Cuckoo Search': 0.8678
}

plot_algorithm_comparison_bars(
    results,
    title="Best Accuracy Comparison",
    save_path="results/plots/bars.png"
)
```

## 🔧 Utilities

### Load Dataset
```python
from src.utils import load_imdb_dataset

X_train, X_val, y_train, y_val, vectorizer = load_imdb_dataset(
    'data/IMDB Dataset.csv',
    test_size=0.2,
    max_features=5000,
    random_state=42
)
```

### Create Sample Dataset
```python
from src.utils import create_sample_dataset

X_train_s, X_val_s, y_train_s, y_val_s = create_sample_dataset(
    X_train, X_val, y_train, y_val,
    sample_fraction=0.1  # Use 10% of data
)
```

### Model Evaluator
```python
from src.utils import ModelEvaluator

evaluator = ModelEvaluator(X_train, X_val, y_train, y_val)

# Evaluate single configuration
accuracy = evaluator.evaluate(params)

# Detailed evaluation
results = evaluator.evaluate_detailed(params)

# Get statistics
stats = evaluator.get_evaluation_stats()
```

## 📝 Example Scripts

### Run Quick Start
```powershell
python examples\quick_start.py
```

### Compare All Algorithms
```powershell
python examples\compare_algorithms.py
```

## 🐛 Troubleshooting

### Module Not Found
```python
import sys
sys.path.append('.')  # Add current directory to path
```

### Out of Memory
```python
# Use sample dataset
from src.utils import create_sample_dataset
X_train_s, X_val_s, y_train_s, y_val_s = create_sample_dataset(
    X_train, X_val, y_train, y_val, sample_fraction=0.1
)
```

### Slow Performance
```python
# Reduce iterations
max_iter = 5
restarts = 2

# Use fewer population
n_bats = 5
n_nests = 10
```

## 📚 Documentation

- **Full README**: `README.md`
- **Algorithm Theory**: `docs/algorithms.md`
- **Setup Guide**: `docs/SETUP.md`
- **Project Complete**: `PROJECT_COMPLETE.md`

## 🔗 Links

- **GitHub**: https://github.com/yourusername/nature-inspired-optimization
- **Kaggle Dataset**: https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews

## 📞 Support

For questions or issues:
1. Check documentation in `docs/`
2. Review example scripts in `examples/`
3. Open GitHub issue
4. Contact: your.email@example.com

---

**Quick Reference v1.0.0** | Last updated: 2025
