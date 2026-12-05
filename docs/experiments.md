# Running and reproducing experiments

Run commands from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/). See the [README](../README.md) for setup, results, and the seven training presets.

## Dataset and split

Extract the [Kaggle GTSRB dataset](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign). The root for the committed manifest contains `Train/` and `Test/`. Supply it with `--data-root`; saved runs may contain paths from another machine.

The [committed split manifest](../configs/splits/gtsrb_v1.json) keeps each traffic-sign track together and holds out roughly 20% of each class's tracks for validation. It has 31,380 training images, 7,829 validation images, and the official 12,630 test images. The split seed and training seed are independent. The training and evaluation scripts read the manifest directly. To prepare a different split, pass the Kaggle folder containing `Train.csv` and `Test.csv` to `scripts/prepare.py --path`.

## Train and score

```bash
uv run python scripts/train.py --config configs/experiments/baseline.yaml --data-root /path/to/gtsrb
```

Training saves the checkpoint with the highest clean validation accuracy in `artifacts/<experiment>/model.keras`, alongside the resolved config, run metadata, metrics, and learning history. Training again with the same experiment name replaces its artifact directory. Use a different experiment name when keeping both runs.

Pass a trained checkpoint from `artifacts/` or [`shared/`](../shared/) to the evaluation command. This example uses the saved four-layer model:

```bash
uv run python scripts/evaluate.py --checkpoint shared/depth4/model.keras \
  --split test --conditions clean rotation zoom brightness lowres --data-root /path/to/gtsrb
```

Use validation for model selection and reserve the official test split for final scoring. Evaluation writes metrics and per-image predictions under the run's `evaluations/` directory. If you want to keep the archived run directory pristine while scoring, evaluate a local copy under `artifacts/`.

The five conditions are defined in [`configs/evaluation.yaml`](../configs/evaluation.yaml). Clean uses standard preprocessing. The other conditions apply a fixed 10° counterclockwise rotation, 1.1× center zoom, a 0.1 brightness increase, or downsampling to 24×24 followed by resizing back to 48×48. The training transformations are configured separately in the preset YAML.

For a single image:

```bash
uv run python scripts/predict.py --checkpoint shared/depth4/model.keras --image /path/to/sign.png
```

## Generate figures and comparisons

Use existing evaluation records and training histories. These commands do not train a model.

```bash
uv run python scripts/report.py run --run shared/depth4 --output artifacts/report/depth4

uv run python scripts/report.py compare --type depth \
  --runs shared/baseline shared/depth3 shared/depth4 \
  --conditions clean rotation zoom brightness lowres

uv run python scripts/report.py compare --type augmentation \
  --runs shared/baseline shared/combined \
  --conditions clean rotation zoom brightness lowres

uv run python scripts/report.py dataset --manifest configs/splits/gtsrb_v1.json
```

`run` writes learning curves, confusion matrices, a per-class F1 plot, and per-class scores. It uses the latest saved clean evaluation for the requested split and can fall back to training metrics for validation. Pass `--split test` to use saved clean test scores. For a training augmentation preview, use an augmented run and pass `--data-root`. Use `report.py conditions --help` to preview the evaluation transformations on dataset images.

`compare` uses validation evaluations and writes CSV, LaTeX, and PNG files under `artifacts/comparisons/`. Compared runs must use compatible training settings, the same validation images, and the same condition parameters. The final report's test scores come from the archived test evaluation JSON files in [`shared/`](../shared/).

## Reproduce a saved run

1. Check the Git commit, framework versions, training seed, and split hash in the run's `metadata.json`. A run marked `git_dirty: true` may have used changes outside its recorded commit.
2. Use the same settings in the run's `config.yaml` with your own `--data-root`. The portable presets use the same training settings. The preset `rotation_only.yaml` corresponds to the archive `shared/rotate_only/`.
3. Compare the selected checkpoint's validation metrics and the relevant evaluation records. CPU and GPU runs may differ slightly. In a copy of a preset, `device: cpu` fixes the device class.

See the [sharing guide](../shared/README.md) for the files kept with an archived run and the [report index](../reports/README.md) for the compiled PDFs. Local datasets, intermediate build files, logs, and new runs stay out of Git.
