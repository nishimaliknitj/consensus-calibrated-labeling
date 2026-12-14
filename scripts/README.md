# Scripts

`collect_from_pod.sh` copies the exact code that produced the paper's numbers from the training server into
`scripts/experiments/` (and the text reports into `results/raw/`). Run it once before the first push.

Pipeline order (xView; NWPU VHR-10 equivalents in `experiments/nwpu/`):

| Step | Script | Output |
|---|---|---|
| 1 | `make_image_level_split.py`, `make_clean_dataset.py`, `chip_unlabeled.py` | TIF-disjoint splits, 640-px chips |
| 2 | `make_copy_paste.py`, `make_rfs_list.py`, `run_train_seed.sh` | teachers B1, B1-CP, B1-RFS |
| 3 | `augment_label_study_v3.py` | 11 augmented variants, automatic labels, per-augmentation label quality |
| 4 | `ensemble_study.py`, `pso_label_config.py` | consensus labels, PSO calibration (`best_theta.json`) |
| 5 | `metaheuristic_compare.py`, `metaheuristic_compare_aegis_v1.py` | six-optimizer study |
| 6 | `make_aug_students.py`, `run_train_seed.sh` | students S_auto / S_manual (3 seeds) |
| 7 | `xview_cvcl*.sh` (xView), `nwpu/*cvcl*` (NWPU) | CVCL students |
| 8 | `bootstrap_ci_v3.py`, `compare_aug_students_v3.py`, `nwpu/size_ap_v2.py`, `nwpu/size_boot_v1.py` | test metrics, bootstrap intervals, size-stratified AP |
