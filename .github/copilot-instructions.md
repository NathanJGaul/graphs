---
description: "Graph neural network link prediction research project using PyTorch Geometric. Focus on implementing and evaluating graph algorithms like Adamic-Adar heuristic."
---

# Graph Link Prediction Project

## Overview

This workspace implements graph neural network algorithms for link prediction tasks, primarily using PyTorch Geometric. The current focus is on heuristic-based methods like Adamic-Adar for predicting missing edges in citation networks (Cora dataset).

## Key Components

- **Core Algorithm**: Adamic-Adar link prediction (`AA(u,v) = Σ_{w ∈ N(u)∩N(v)} 1/log(degree(w))`)
- **Evaluation**: ROC-AUC and Average Precision metrics
- **Datasets**: Planetoid Cora (single graph) and TUDataset ENZYMES (multi-graph)

## Development Workflow

### Setup

```bash
uv sync  # Install dependencies
```

### Running Experiments

```bash
uv run heuristics.py    # Adamic-Adar on Cora
uv run cora.py         # Dataset inspection
uv run loading_dataset.py  # Multi-graph loading
```

### Code Quality

- **Linting**: `ruff check .` (2-space indent, 88-char lines)
- **Python**: 3.14+ required
- **Style**: Type hints, docstrings, clear naming

## Architecture Decisions

### Data Structures

- Adjacency lists as `dict[int, set[int]]` for O(1) neighbor intersection
- Pre-computed node degrees for efficient scoring
- PyTorch tensors for batch processing

### Evaluation Strategy

- 80/10/10 train/val/test split using `RandomLinkSplit`
- Undirected graphs with 1:1 positive/negative sampling
- Candidate edge sampling for top-k predictions (500 nodes by default)

## Conventions

### Code Style

- **Indentation**: 2 spaces (configured in ruff)
- **Line length**: 88 characters
- **Imports**: Group standard library, third-party, local
- **Type hints**: Use for all function parameters and return types
- **Docstrings**: Google-style with Args/Returns sections
- **Naming**: snake_case for functions/variables, PascalCase for classes

### Naming

- `score_*` methods for prediction functions
- `evaluate_*` for metrics computation
- `print_*` for output formatting

## Common Pitfalls

### Path Issues

- Avoid hard-coded `/tmp/` paths - use `tempfile` or configurable locations
- Cross-platform compatibility for dataset storage

### Performance

- Candidate generation is O(n²) - limit sampling for large graphs
- Batch processing preferred over individual scoring

### Edge Cases

- Handle degree=1 nodes (log(1)=0 avoided in code)
- Validate edge labels and graph connectivity
- Check for empty candidate sets

## Contributing

### Adding New Heuristics

1. Create predictor class inheriting from base pattern
2. Implement `score_pair()`, `score_batch()`, `score_edges()`
3. Add evaluation in main pipeline
4. Update docstrings with algorithm formula

### Experiment Tracking

- Log hyperparameters and results
- Document findings in comments or separate analysis files
- Consider adding unit tests for scoring functions

## Related Files

- [heuristics.py](heuristics.py) - Main Adamic-Adar implementation
- [pyproject.toml](pyproject.toml) - Dependencies and config
- [README.md](README.md) - Project documentation (currently empty)</content>
  <parameter name="filePath">c:\Users\natha\Development\graphs\.github\copilot-instructions.md
