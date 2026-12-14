# Reproducing the paper

1. Environment: `conda env create -f environment.yml` (Ultralytics 8.4.189, PyTorch 2.14.1, CUDA 13.0).
2. Data: follow `datasets/README.md`.
3. Code: `bash scripts/collect_from_pod.sh` (maintainers) - the experiment scripts are in `scripts/experiments/`.
4. Run the pipeline in the order of `scripts/README.md`. Every training uses `workers=0`, three seeds, and the settings in
   `configs/train_yolo11s.yaml`; the test split is evaluated once per final model.
5. Compare with `results/RESULTS.md`. Expect small differences on a different GPU or software version.
