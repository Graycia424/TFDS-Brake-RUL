# 分组训练与评估 / Grouped training and evaluation

Run the commands below from the repository root. The [synthetic demo](../examples/synthetic_label_demo.py) and [regression checks](../tests/test_synthetic_pipeline.py) can run without private images or model weights. The commands that take labels, images and checkpoints use the corresponding locally authorized files.

## Detector training and augmentation

The bundled `configs/data.yaml` points to `data/{train,valid,test}/images` at the project root. Place the corresponding YOLO annotations in each split's `labels` directory. Run `python tools/train.py` for the main detector. To compare augmentations, run each arm with the same dataset, initial model, seed, and training budget.

```bash
python experiments/run_yolo_ablation.py --task exp2 --augmentation no_spatial
python experiments/run_yolo_ablation.py --task exp2 --augmentation no_mix
python experiments/run_yolo_ablation.py --task exp2 --augmentation all
python experiments/ablation_yolo.py --plot augmentation
```

The figure `experiment2_augmentation.png` uses validation mAP@50 from the last epoch present in all three run logs. For repeated runs, pass the three exact run directories to `--augmentation-runs` in the order shown above. To exercise the training path offline with a synthetic YOLO dataset, pass the same `--data /path/to/configs/data.yaml --model yolov8n.yaml --epochs 1 --imgsz 64 --batch 2 --workers 0 --device cpu` to each training command.

## Sample identity and split

The vehicle split below applies to the thickness regressors. With the default paths, their source images come from the detector's training directory. To evaluate the full pipeline on unseen vehicles, reserve those vehicles before training either stage and use their original images for the paired evaluation. The historical MAE values in the README come from the original project run. Its public summary gives aggregate errors without specifying the sample count or vehicle split.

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

For older tools that expect original-image names in the `filename` column, run `python src/generate_full_labels.py`. It reads `data/vit_data/labels.csv`, writes `data/vit_data/full_labels.csv` for rows whose original images exist under `data/train/images/`, and reports how many originals were missing.

The evaluator uses the same held-out originals for the direct geometry baseline, ROI regression and full-image regression. It records one row per original and a reason per missing result. The summary includes each method's prediction coverage on the full test split, its MAE on labeled and evaluable samples, and paired MAE on the common samples for each comparison. The reference column represents a comparable relative scale. Calibration of geometric scores to measured millimeters uses a separate fit and an independent validation set.

## Plotting label-source comparisons

Use the same eligible training images and draw count to isolate the effect of changing the label source. Here the three source comparisons use clear cases only. A fourth run varies the fraction of difficult cases while keeping the fusion strategy and draw count fixed. The example uses 64 draws per epoch. Choose a suitable budget for the data and save separate experiment families in separate output directories.

```bash
python experiments/run_data_ablation.py --strategy geometry_only --ratio 0 --train-draws 64 --output logs/label_comparison
python experiments/run_data_ablation.py --strategy ledger_only --ratio 0 --train-draws 64 --output logs/label_comparison
python experiments/run_data_ablation.py --strategy fusion --ratio 0 --train-draws 64 --output logs/label_comparison
python experiments/run_data_ablation.py --strategy fusion --ratio 0.5 --train-draws 64 --output logs/label_comparison
python tools/plot_ablations.py --results logs/label_comparison --plot both --output-dir logs/label_comparison/figures
```

The two figures read the completed runs' best validation MAE. The source comparison checks the sampled training identities, validation identities and targets, split, and training settings. The sample-mix plot allows the training identities to vary with the requested fraction. Older summaries without this information require a new run. A legacy entry point, `experiments/ablation_dataset.py`, uses the same plotting code. The historical freezing-strategy illustration labels its simulated training series. The grouped ViT ablation runner writes measured validation metrics to CSV.

## Paired occlusion diagnostic

```bash
python experiments/run_occlusion.py --checkpoint weights/vit_roi_best.pth --mask-width 8 --mask-height 20 --seed 42
```

This compares each fixed ROI with two copies that have the same mask size, position along the vertical axis and fill color. One masks the mark and the other masks a non-overlapping control region. Choose a mask size that covers the visible mark in the intended protocol. The CSV records signed prediction changes, mask coordinates and failure reasons. The summary averages the difference in absolute prediction change by group. Natural-occlusion error and remaining-life evaluation require measured project data.

For a training comparison, run the same data-ablation configuration twice with `--occlusion mark --mask-size 8 20` and `--occlusion control --mask-size 8 20`. Both arms use the same seed, sample draws and targets. Only ROI crops with the recorded mark center and crop coordinates receive the controlled mask. The run metadata records the number of masked draws.

## Cleaning local outputs

`python tools/clear.py` previews the existing project-root directories `labels/`, `runs/` and `vit_data/`, plus individual `*.cache` files. Review that list before using `--apply` to delete the listed outputs, which can include trained detector checkpoints.
