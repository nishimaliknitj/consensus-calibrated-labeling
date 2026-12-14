# Consensus-Calibrated Automatic Object Labeling

Code, configuration and results supporting the manuscript

> **N. Madaan, R. Dhir, and N. Sharma**, "Consensus-Calibrated Automatic Object Labeling for Unlabeled Augmented Remote Sensing Imagery," submitted to *IEEE Transactions on Geoscience and Remote Sensing*, 2026.

The framework labels an unlabeled, augmented remote sensing dataset automatically and measures the labels against manual annotations that no stage of the pipeline sees.

![Automatic labels on one xView chip under eight augmentations](figures/qual_xview_labels.png)

## Method in one paragraph

Three YOLO11s teachers (plain, copy-paste, repeat-factor sampling) are trained on a small labeled set. Each teacher predicts on four views of every unlabeled or augmented image (640/960 px, with and without a horizontal flip), giving 12 candidate sets. Weighted boxes fusion turns them into one label set: a box is kept if its agreement score, the confidence-weighted share of views that support it, reaches a head- or tail-class threshold. The seven parameters of this rule work without labels (default), or are calibrated by particle swarm optimisation with a label-free or a 32-image fitness. A student YOLO11s is trained on the labeled set and the automatic labels, with an exact D4 cross-view consistency loss (CVCL) that needs no labels.

## Repository layout

| Folder | Contents |
|---|---|
| `src/cclabel/` | Reference implementation of the core equations: consensus fusion, D4 maps, PSO, label metrics, size bins |
| `tests/` | Unit tests for `cclabel` (run by GitHub Actions) |
| `configs/` | All parameters reported in the paper (consensus rule, PSO, augmentations, training, CVCL, evaluation) |
| `scripts/` | `collect_from_pod.sh` (copies the exact experiment code into `scripts/experiments/`) and the pipeline order |
| `tools/` | `auto_label.py`: standalone labeler for new images (needs the released teacher weights) |
| `datasets/` | How to download xView and NWPU VHR-10 and rebuild the splits |
| `weights/` | Links to released weights (not stored in git) |
| `results/` | Result tables of the paper |
| `figures/` | Figures of the paper |
| `latex/`, `paper/` | Manuscript source and PDF |
| `docs/` | Method details and reproduction guide |
| `examples/` | Minimal example of the consensus rule on toy boxes |

## Installation

```bash
git clone https://github.com/<user>/consensus-calibrated-labeling.git
cd consensus-calibrated-labeling
conda env create -f environment.yml && conda activate cclabel     # or: pip install -r requirements.txt
pip install -e .
pytest -q                                                           # unit tests
```

The experiments used Ultralytics 8.4.189, PyTorch 2.14.1 (CUDA 13.0), one NVIDIA H200 GPU partition (MIG 3g.71gb).

## Usage

Label new images with the released teachers:

```bash
python tools/auto_label.py --input my_image.tif               # writes YOLO labels, a CSV and an annotated image
python tools/auto_label.py --input images/ --gt labels/       # also scores the labels against manual ones
```

Use the consensus rule in your own code:

```python
from cclabel import fuse, THETA_DEFAULT
boxes, scores, classes = fuse(views, THETA_DEFAULT, tail_mask)
```

Reproduce the experiments: see [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

## Main results

| | Result |
|---|---|
| Augmented xView images labeled automatically | 88,220 (8,020 chips x 11 variants) |
| Label F1, NWPU VHR-10, 10% / 20% labeled (1 teacher -> consensus) | 76.1 / 81.8 -> 80.2 / 85.4 |
| Label F1, xView (1 teacher -> consensus) | 64.5 -> 68.0 |
| NWPU VHR-10, 20% labeled, test mAP50: teacher / student / + CVCL / manual labels | 82.4 / 88.6 / 91.6 / 93.7 |
| Paired gain over Efficient Teacher (NWPU 20%) | +7.2 to +10.2 mAP50 |
| xView test mAP50, our labels vs. manual labels (seeds 0/1/2) | 27.3/25.0/26.2 vs. 26.9/27.0/26.5 |

All tables: [`results/RESULTS.md`](results/RESULTS.md).

## Data and licenses

- Code: MIT License ([`LICENSE`](LICENSE)).
- xView is distributed under CC BY-NC-SA 4.0; automatic labels derived from it are released under the same license ([`LICENSE-DATA.md`](LICENSE-DATA.md)).
- NWPU VHR-10 is for research use only; this repository does not redistribute its images.

## Citation

See [`CITATION.cff`](CITATION.cff).

```bibtex
@article{madaan2026consensus,
  author  = {Madaan, Nishi and Dhir, Renu and Sharma, Nonita},
  title   = {Consensus-Calibrated Automatic Object Labeling for Unlabeled Augmented Remote Sensing Imagery},
  journal = {IEEE Transactions on Geoscience and Remote Sensing},
  year    = {2026},
  note    = {Submitted}
}
```

## Contact

Nishi Madaan, Department of Computer Science and Engineering, Dr. B. R. Ambedkar National Institute of Technology Jalandhar, India.
