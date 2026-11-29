# 分组训练与评估 / Grouped training and evaluation

Run the commands below from the repository root. The [synthetic demo](../examples/synthetic_label_demo.py) and [regression checks](../tests/test_synthetic_pipeline.py) can run without private images or model weights. The commands that take labels, images and checkpoints use the corresponding locally authorized files.

## Sample identity and split

```bash
python src/prepare_vit_dataset.py --source data/train/images --yolo weights/detector.pt
python -m src.sample_manifest --labels data/vit_data/labels.csv --groups data/vit_data/groups.csv --output data/vit_data/split_manifest.csv
```

The label export retains `filename`, `remain_ratio`, `side` and `status`. New rows include the original file name and sample key, selected ROI, mark center, distance in pixels, unitless geometry score, label source and failure reason. A missing target stays blank or `-1.0`. Zero is a valid score. Original images with missing crops remain in the labels and split manifest so coverage includes them.

The grouping file has one row per recorded sample. Use `sample_key` and `vehicle_id` for vehicle-level holdout. Include `site_id` with `--holdout-site SITE` to reserve that site's vehicles for test. If vehicle IDs are unavailable, use a verified same-shoe or same-capture `group_id`, including installation position and replacement cycle where relevant. Report the grouping level used. Old ROI CSVs can be joined by the filename stem with the final `_roi` removed. An explicit key and original filename resolve ambiguous stems. Group metadata can also be embedded in the label CSV.

## Training and paired evaluation

```bash
python tools/train_vit.py
python tools/train_vit_full.py
python experiments/run_vit_ablation.py --head linear
python experiments/run_data_ablation.py --strategy geometry_only --target actual_ratio
python experiments/run_data_ablation.py --strategy fusion --ratio 0.4 --target actual_ratio
python experiments/run_yolo_ablation.py --yolo weights/detector.pt --target actual_ratio
```

ROI and full-image training use the same label CSV, group manifest and validation split. Data ablation selects the declared training label column. Geometry accepts `ratio_geometry` or the legacy `Auto_Calculated` rows. Ledger and fusion require `ratio_ledger` and `ratio_fusion`, respectively. Use a common independent reference column such as `actual_ratio` for validation and held-out comparison. Give each arm the same measured sample identities and initial seed when comparing label sources. Keep the manifest, label version, seed, configuration and checkpoint with each run. Use `--no-pretrained --epochs 1` for an offline synthetic training check.

ViT head, loss, and freeze ablations consume the same group manifest and use its train and validation rows. The ablations preserve the chosen loss in the log and select checkpoints using the common validation MAE. Metrics and checkpoints are written to `logs/ablation_vit_grouped/` by default. Pass `--target actual_ratio` to train and validate on an independent relative thickness label when it is available.

The evaluator uses the same held-out originals for the direct geometry baseline, ROI regression and full-image regression. It records one row per original and a reason per missing result. The summary includes each method's prediction coverage on the full test split, its MAE on labeled and evaluable samples, and paired MAE on the common samples for each comparison. The reference column represents a comparable relative scale. Calibration of geometric scores to measured millimeters uses a separate fit and an independent validation set.

## Paired occlusion diagnostic

```bash
python experiments/run_occlusion.py --checkpoint weights/vit_roi_best.pth --mask-width 8 --mask-height 20 --seed 42
```

This compares each fixed ROI with two copies that have the same mask size, position along the vertical axis and fill color. One masks the mark and the other masks a non-overlapping control region. Choose a mask size that covers the visible mark in the intended protocol. The CSV records signed prediction changes, mask coordinates and failure reasons. The summary averages the difference in absolute prediction change by group. Natural-occlusion error and remaining-life evaluation require measured project data.

For a training comparison, run the same data-ablation configuration twice with `--occlusion mark --mask-size 8 20` and `--occlusion control --mask-size 8 20`. Both arms use the same seed, sample draws and targets. Only ROI crops with the recorded mark center and crop coordinates receive the controlled mask. The run metadata records the number of masked draws.
