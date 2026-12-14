# Datasets

## xView
1. Register and download from the official site (https://challenge.xviewdataset.org), license CC BY-NC-SA 4.0.
2. TIF-disjoint split: 9,292 labeled training chips, 8,020 unlabeled chips (from 281 TIFs), 2,929 validation chips
   (halves A and B), 106 test TIFs. Chips are 640 x 640 at native resolution, stride 640.
3. Rebuild: `scripts/experiments/make_image_level_split.py`, `make_clean_dataset.py`, `chip_unlabeled.py`; check with `verify_split.py`.

## NWPU VHR-10
1. Source: 650 positive and 150 negative images (G. Cheng, J. Han, P. Zhou, L. Guo, 2014); research use only.
2. For each of three data seeds, positives are split 70/10/20 into train/val/test; the labeled ratio (10, 20, 30%) is taken
   over the training positives; all 150 negatives are added to every labeled set as background images.
   Images are zero-padded to square and resized to 640.
3. Rebuild: `scripts/experiments/nwpu/prepare_nwpu.py`.
