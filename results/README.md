# Results Directory

This directory stores outputs from optimization experiments.

## Structure

```
results/
├── plots/           # Visualization outputs
│   ├── convergence_comparison.png
│   ├── accuracy_comparison.png
│   └── summary_plot.png
│
└── logs/            # Optimization logs and metrics
    └── experiment_log.txt
```

## Generated Files

### Plots
- `bat_algorithm_convergence.png` - Bat Algorithm convergence curve
- `cuckoo_search_convergence.png` - Cuckoo Search convergence curve
- `pso_comparison.png` - PSO training/validation comparison
- `convergence_comparison.png` - Multi-algorithm comparison
- `accuracy_comparison.png` - Bar chart of best accuracies
- `summary_plot.png` - Comprehensive summary with 4 subplots

### Logs
Optimization logs are stored here with timestamps and detailed metrics.

## Usage

Plots are automatically saved when running examples:

```python
from src.utils import plot_convergence

plot_convergence(
    history,
    title="My Algorithm",
    save_path="results/plots/my_algorithm.png"
)
```

## .gitignore
Generated files are excluded from version control but the directory structure is preserved.
