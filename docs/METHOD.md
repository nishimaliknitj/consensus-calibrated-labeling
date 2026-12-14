# Method

1. **Augmented dataset**: every unlabeled image gets 11 variants (`configs/augmentations.yaml`).
2. **Teachers**: three YOLO11s models trained on the labeled set only (plain, copy-paste, repeat-factor sampling).
3. **Candidates**: each teacher predicts on 4 views (640/960 px x horizontal flip); flipped boxes are mapped back.
4. **Consensus** (`src/cclabel/consensus.py`): weighted boxes fusion; a fused box is kept if its agreement score
   reaches tau_head or tau_tail.
5. **Calibration** (`src/cclabel/pso.py`): PSO over the 7 parameters with J_GT (32 labeled images) or J_LF (no labels).
6. **Evaluation of labels** (`src/cclabel/metrics.py`): class-aware one-to-one matching at IoU 0.5 on validation half B,
   whose manual labels no stage sees.
7. **Student + CVCL** (`src/cclabel/d4.py`): exact cell map pi_T and side permutation sigma_T for D4 transforms;
   symmetric KL on confident cells, ramped up over 5 epochs.
