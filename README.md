# Traffic Sign CNN Experiments

CSCI 441 project investigating how data augmentation techniques and CNN depth affect traffic sign classification accuracy on clean and altered images from [GTSRB](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign).

[Final report](reports/final_report.pdf) · [Saved models and metrics](shared/) · [Experiment guide](docs/experiments.md)

## Results

Accuracy (%) on the same 12,630 held-out test images. Each preset was trained once.

| Training preset | Clean | Rotation | Zoom | Brightness | Low-res |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Baseline, 2 layers](configs/experiments/baseline.yaml) | 67.21 | 57.56 | 66.39 | 62.57 | 49.68 |
| [Rotation only](configs/experiments/rotation_only.yaml) | 66.22 | 64.13 | 63.82 | 62.45 | 44.44 |
| [Zoom only](configs/experiments/zoom_only.yaml) | 69.71 | 54.91 | 67.18 | 61.91 | 51.69 |
| [Brightness only](configs/experiments/brightness_only.yaml) | 73.29 | 63.00 | 70.44 | 71.57 | 50.51 |
| [Combined augmentation](configs/experiments/combined.yaml) | 71.69 | 68.92 | 73.31 | 71.65 | 55.84 |
| [3 layers](configs/experiments/depth3.yaml) | 90.85 | 79.59 | 88.81 | 88.65 | 72.97 |
| [4 layers](configs/experiments/depth4.yaml) | **96.96** | **94.58** | **96.15** | **95.90** | **90.63** |

Among the two-layer models, brightness-only augmentation led on clean images and combined augmentation led on all four altered conditions. The four-layer model led across all five conditions.

## Run the baseline

From the repo root, use Python 3.12 and [uv](https://docs.astral.sh/uv/). Extract GTSRB and pass the directory containing `Train/` and `Test/`. The repo includes the split manifest.

```bash
uv sync --locked
uv run python scripts/train.py --config configs/experiments/baseline.yaml --data-root /path/to/gtsrb
uv run python scripts/evaluate.py --checkpoint artifacts/baseline/model.keras \
  --split test --conditions clean rotation zoom brightness lowres --data-root /path/to/gtsrb
```

The evaluation conditions are defined in [`configs/evaluation.yaml`](configs/evaluation.yaml). Pick another preset from the table to train it, or see the [experiment guide](docs/experiments.md) for evaluating saved models and generating figures. Run the tests with `uv run pytest`.
