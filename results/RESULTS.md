# Results (mean of three seeds unless stated; 95% paired bootstrap intervals in brackets)

## Label F1 on NWPU VHR-10 validation half B (%)
| Labeling rule | 10% | 20% | 30% |
|---|---|---|---|
| 1 teacher, 1 view | 76.1 | 81.8 | 89.0 |
| 1 teacher, 4 views | 79.7 | 81.5 | 88.5 |
| 3 teachers, 1 view | 80.2 | 84.8 | 89.1 |
| 3 teachers, 4 views (default, label-free) | 80.2 | 85.4 | 89.1 |
| + PSO, J_GT (32 images) | 80.3 | 85.2 | 88.8 |
| + PSO, J_LF (label-free) | 75.6 | 84.5 | 89.4 |
| Efficient Teacher pseudo-labels | - | 80.2 | - |

## Label quality on xView validation half B (%)
| Labeling rule | P | R | F1 | tail F1 |
|---|---|---|---|---|
| Single teacher (B2) | 62.6 | 66.4 | 64.5 | - |
| Calibrated consensus | 68.1 | 68.0 | 68.0 | 35.5 |

Per augmentation (Fig. `figures/aug_f1.pdf`): colour changes cost at most 0.8 F1 points, geometric changes at most 3.1;
Gaussian noise, blur and JPEG-30 cost 13-15 points, mostly through recall (noise: P 73.5 / R 41.6; blur: P 73.8 / R 43.3;
JPEG-30: P 57.5 / R 51.4). The labeler produced 204,126 boxes on the 8,020 unlabeled chips and labeled all 88,220 augmented images.

## NWPU VHR-10 test, mAP50 / mAP50-95 (%)
| Method | 10% | 20% | 30% |
|---|---|---|---|
| B1-CP teacher | 73.8 / 46.0 | 82.4 / 52.5 | 89.1 / 58.3 |
| Student on our labels (V0) | 81.5 / 52.7 | 88.6 / 58.6 | 91.4 / 60.5 |
| + CVCL geometric (V1) | 86.0 / 56.5 | 90.9 / 61.6 | 94.0 / 64.1 |
| + CVCL geometric + photometric (V2) | 84.8 / 56.5 | 91.6 / 61.3 | 93.5 / 63.7 |
| Manual labels (oracle) | 94.3 / 63.2 | 93.7 / 61.7 | 94.0 / 62.4 |

V1 - V0 (mAP50): +4.5 [3.0, 6.0], +2.3 [1.3, 3.7], +2.6 [1.5, 4.2].
Versus Efficient Teacher at 20% (paired, mAP50): V0 +7.2 [5.0, 8.8], V1 +9.5 [7.3, 11.3], V2 +10.2 [7.9, 11.9].

## xView test, mAP50 (%), seeds 0 / 1 / 2
| Method | mAP50 |
|---|---|
| B1-CP teacher | 26.2 |
| B2: single-teacher labels | 26.9 |
| Student on our labels | 27.3 / 25.0 / 26.2 |
| + CVCL (box-only) | 25.7 / 26.6 / 26.3 |
| Student on manual labels | 26.9 / 27.0 / 26.5 |

Full tables, including the six-optimizer study, ablations and the size-stratified analysis: the manuscript in `paper/`.
Raw text reports: `results/raw/` (filled by `scripts/collect_from_pod.sh`).
