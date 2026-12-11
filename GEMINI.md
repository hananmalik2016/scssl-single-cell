# Project Coding Rules
- Stack: Python 3.10+, PyTorch, scanpy, anndata, scikit-learn, numpy, matplotlib ONLY.
- Do NOT use PyTorch Lightning, Hydra, OmegaConf, lightly, or custom logging wrappers.
- Keep files flat in the root directory. No nested src/ packages or abstract base classes.
- Write concise, idiomatic research code. No multi-line docstrings on obvious functions, no emojis anywhere, and no defensive try/except blocks around standard tensor ops.
- Use simple argparse flags for hyperparameters and standard print() statements for epoch loss.
