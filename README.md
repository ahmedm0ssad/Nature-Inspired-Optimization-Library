# Nature-Inspired Optimization Library

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An installable Python library implementing **7 nature-inspired metaheuristic optimization algorithms from scratch**, applied to **machine-learning hyperparameter tuning**. Built for the **Nature-Inspired Computation (DSAI 403)** course.

## Algorithms

| Algorithm | Type | Strategy |
|---|---|---|
| **Hill Climbing** | Local search | Greedy neighbor selection with random restarts |
| **Simulated Annealing** | Probabilistic | Temperature-based acceptance with cooling schedule |
| **Tabu Search** | Memory-based | Tabu list to prevent cycling + aspiration criteria |
| **Bat Algorithm** | Swarm | Echolocation-inspired (frequency, loudness, pulse rate) |
| **Cuckoo Search** | Population | Lévy flights + nest abandonment |
| **Particle Swarm Optimization (PSO)** | Swarm | Cognitive + social learning components |
| **Grey Wolf Optimizer (GWO)** | Swarm | Hierarchical wolf-pack hunting (alpha/beta/delta) |

## Applications

- **Primary** — RandomForest hyperparameter tuning for **IMDB sentiment analysis** (50K reviews, TF-IDF): accuracy range **85.4%–86.8%**
- **Deep Learning** — PSO for **U-Net hyperparameter tuning** on CIFAR-10
- Originally a 3,600-line notebook, refactored into a clean, installable Python package

## Repository Structure

```
Nature-Inspired-Optimization-Library/
├── src/
│   ├── algorithms/               # 7 algorithm implementations
│   │   ├── hill_climbing.py
│   │   ├── simulated_annealing.py
│   │   ├── tabu_search.py
│   │   ├── bat_algorithm.py
│   │   ├── cuckoo_search.py
│   │   ├── particle_swarm.py
│   │   └── grey_wolf.py
│   └── utils/
│       ├── data_loader.py        # IMDB dataset loading
│       ├── evaluator.py          # model evaluation framework
│       └── visualization.py      # convergence/parameter plots
├── examples/
│   ├── quick_start.py
│   ├── compare_algorithms.py
│   └── grey_wolf_example.py
├── docs/
│   ├── SETUP.md
│   └── algorithms.md             # algorithm theory & parameter guides
├── data/                         # dataset instructions
├── results/                      # outputs
├── Nature_inspired_Practice.ipynb  # original notebook
├── setup.py
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

The dataset is downloaded automatically via `src.utils.data_loader` (IMDB 50K reviews).

## Quick Start

```python
from src.algorithms import HillClimbing
from src.utils import load_imdb_dataset, ModelEvaluator

X_train, X_val, y_train, y_val, vectorizer = load_imdb_dataset('path/to/imdb.csv')
evaluator = ModelEvaluator(X_train, X_val, y_train, y_val)

search_space = {
    "n_estimators": [10, 50, 100, 200],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

hc = HillClimbing(search_space=search_space, evaluate_fn=evaluator.evaluate,
                  max_iter=20, restarts=3)
best_params, best_score = hc.optimize()
print(f"Best Parameters: {best_params}")
print(f"Best Score: {best_score:.4f}")
```

All algorithms share a consistent interface:

```python
class Algorithm:
    def __init__(self, search_space, evaluate_fn, **params): ...
    def optimize(self): ...          # returns best solution
    def get_history(self): ...       # returns optimization history
```

## Results (IMDB)

| Algorithm | Best Accuracy | Evaluations |
|---|---|---|
| Hill Climbing | 0.8542 | ~60 |
| Simulated Annealing | 0.8598 | ~50 |
| Tabu Search | 0.8612 | ~75 |
| Bat Algorithm | 0.8635 | ~150 |
| Cuckoo Search | 0.8678 | ~300 |

*Results may vary with random initialization and dataset split.*

## Features

- Clean, object-oriented implementations with consistent API
- Built-in evaluation tracking and optimization history
- Multi-core support (`n_jobs=-1` for RandomForest)
- Convergence plots, comparison charts, parameter-evolution visualization

## Author

**Ahmed Mossad** — Data Science & AI, Zewail City

- GitHub: [@ahmedm0ssad](https://github.com/ahmedm0ssad)
- LinkedIn: [Ahmed Mossad](https://linkedin.com/in/ahmed-mossad-4528202b2)

## License

MIT — see [LICENSE](LICENSE).