# ML_Hackathon

Workspace for the COMSATS Technoverse Machine Learning Hackathon.

## Repository Layout

- `src/`: Modular Python code for data loading, feature engineering, training, evaluation, and inference.
- `configs/`: Experiment configuration files.
- `notebooks/`: Exploration and Google Colab runner notebooks.
- `data/`: Local datasets (gitignored; store full datasets on Google Drive for Colab).
- `models/`: Saved model checkpoints and weights (gitignored).
- `logs/`: Experiment metrics, cross-validation summaries, and run logs.
- `submissions/`: Generated prediction files (large prediction files gitignored).

## Workflow

1. Edit and test code locally in `src/`.
2. Commit and push changes to `ML_Hackathon`.
3. Execute training on Google Colab GPU runtimes via `google-colab-cli` (or the Colab notebook runner).
4. Record cross-validation scores and errors in `logs/` after every run.
