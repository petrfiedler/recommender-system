# Recommender System

This repository contains a comprehensive machine learning pipeline for a hybrid recommender system. It combines classical matrix factorization techniques with deep learning architectures to generate, evaluate, and ensemble user recommendations under constrained budget allocations.

## Key Features

- **Alternating Least Squares (ALS):** Highly optimized collaborative filtering model leveraging sparse matrix factorization (`implicit` library).
- **Neural Collaborative Filtering (NCF):** A PyTorch-based model fusing Generalized Matrix Factorization (GMF) and Multi-Layer Perceptrons (MLP) for deep feature interactions.
- **Ensemble Ranking:** Methodologies to combine model scores and re-rank candidates for maximum confidence.
- **Budget Allocation Engine:** Custom vector-optimized algorithms designed to distribute a finite global/user recommendation budget effectively across candidate items.
- **Modular Object-Oriented Architecture:** Extensible abstractions (`base_recommender.py`) ensuring clean model inheritance and rapid experimentation.

## Repository Structure

```text
.
├── src/
│   ├── recommenders/                 # Core prediction & distribution logic
│   │   ├── base_recommender.py       # Abstract recommender interface
│   │   ├── als_recommender.py        # ALS implementation 
│   │   ├── ncf_recommender.py        # NCF offline evaluation bridge
│   │   └── budget_distributor.py     # Budget constraint logic
│   └── training/
│       └── train_ncf.py              # PyTorch training pipeline & dataset handling
├── notebooks/                        # Numbered experimental research steps
│   ├── 01_als_phase1_evaluation.ipynb
│   ├── 02_als_phase2_evaluation.ipynb
│   ├── 03_ncf_evaluation.ipynb
│   ├── 04_ensemble_phase1.ipynb
│   └── 05_ensemble_phase2.ipynb
├── data/
│   └── input/
│       └── reclist.npy               # Initial candidate subset items per user
├── docs/
│   └── project_presentation.pdf      # Detailed technical overview & results
└── artifacts/                        # Output directory (ignored by git)
    ├── runs/                         # PyTorch TensorBoard & checkpoints
    └── matrices/                     # Exported prediction confident matrices
```

## Getting Started

### Prerequisites
- Python 3.10+
- PyTorch
- NumPy
- Implicit

### Data Setup
The project expects input data inside the `data/input/` directory.

> **Note:** The full interaction matrix (`batch_final.npy`) is intentionally excluded from version control due to file size. To fully reproduce the training workflows, place your local interaction dataset at `data/input/batch_final.npy`.

### Running the Subsystems
1. **Model Training (NCF):**
   Run the PyTorch pipeline to embed the dataset and evaluate neural recommendations.
   ```bash
   python src/training/train_ncf.py --epochs 30 --batch_size 2048 --learning_rate 0.01 
   ```
2. **Experimentation & Ensembling:**
   Explore the `notebooks/` directory sequentially. The notebooks document the end-to-end evaluation flow, model ensembling, and final Phase 1 / Phase 2 submissions processing.

## Architecture & Performance

The codebase has been refactored for maximum performance:
- All evaluation and ranking mechanisms are vectorized using specialized `NumPy` indexing methods (`np.argpartition`, `einsum`, fast interleaving).
- Training data is efficiently managed via PyTorch Datasets with dynamic negative sampling logic.
- File I/O avoids slow Python loops, flushing heavy matrices directly to disk safely.
