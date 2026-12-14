# Contributing

1. Fork the repository and create a branch: `git checkout -b fix/short-name`.
2. Install in editable mode (`pip install -e .`) and run `pytest -q` before committing.
3. Keep changes to the experiment code in `scripts/experiments/` separate from the reference package in `src/cclabel/`:
   the experiment code reproduces the paper and should not change behaviour.
4. Open a pull request that describes what changed and why.

Bug reports and questions are welcome as GitHub issues.
