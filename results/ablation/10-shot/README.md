# 10-shot training settings

Every model used the same 10 labelled lesions per diagnosis within each of five repeats.
The plain model starts from random weights and uses no augmentation or weight decay.
All runs used ResNet-18, the original training and evaluation splits, and a 50-epoch budget.
Each checkpoint was chosen on validation. The plain rate sweep chose the common rate
of **0.0001** by mean validation balanced accuracy. At that rate we crossed both
starting points, both weight-decay settings, and five augmentation recipes. We then
retuned the validation-winning recipe across the same three learning rates.

The selected recipe was **pretrained**, augmentation **flips_rotation**, weight decay
**off**, and learning rate **0.0001**.
This is the best configuration selected by this validation procedure among the
recipes and rates it compared. The original test split had already been used for
the main study, so these test results are exploratory.

## What changed at each step

Scores show mean ± sample standard deviation over five repeats. Test differences
are in percentage points, paired by repeat. Augmentation, decay, and ImageNet
rows each use the plain setup at the common rate as their reference unless the
row adds a setting to another recipe, in which case that recipe without the
addition is the reference. The last row compares the final recipe
with the original plain baseline. The penultimate row compares with the plain
setup at the common rate.

| Change | Validation balanced accuracy | Test balanced accuracy | Test difference |
|---|---:|---:|---:|
| Plain baseline | 38.5% ± 4.4 | 32.5% ± 3.8 | — |
| Change only learning rate | 40.6% ± 3.6 | 36.7% ± 1.8 | +4.2 ± 5.5 |
| Add flips only | 41.9% ± 1.5 | 40.3% ± 2.6 | +3.7 ± 3.5 |
| Add quarter-turns only | 41.7% ± 4.2 | 39.8% ± 2.7 | +3.1 ± 3.0 |
| Add quarter-turns to flips | 42.8% ± 3.7 | 38.7% ± 3.8 | -1.6 ± 2.2 |
| Add lighting changes | 43.6% ± 3.6 | 39.5% ± 4.3 | +0.8 ± 2.0 |
| Add weight decay only | 40.6% ± 3.6 | 36.7% ± 1.8 | +0.0 ± 0.0 |
| Change only starting weights to ImageNet | 44.4% ± 3.3 | 43.9% ± 1.6 | +7.2 ± 3.1 |
| Turn on every change at the common rate | 49.6% ± 3.2 | 47.1% ± 4.6 | +10.4 ± 6.0 |
| Add decay to pretrained with extended augmentation | 49.6% ± 3.2 | 47.1% ± 4.6 | +0.0 ± 0.0 |
| Selected combination at common rate | 50.8% ± 4.0 | 46.8% ± 3.0 | +10.1 ± 4.4 |
| Selected combination after rate sweep | 50.8% ± 4.0 | 46.8% ± 3.0 | +14.3 ± 2.4 |

## Learning-rate sweep

The final rate is selected using the validation column. Test scores are shown
to assess that choice. A higher test score for a different rate does not change
the selection.

| Recipe | Learning rate | Validation balanced accuracy | Test balanced accuracy |
|---|---:|---:|---:|
| Plain setup | 0.0001 | 40.60% ± 3.57 | 36.7% ± 1.8 |
| Plain setup | 0.001 | 38.54% ± 4.41 | 32.5% ± 3.8 |
| Plain setup | 0.01 | 35.32% ± 4.12 | 28.1% ± 2.7 |
| Selected combination | 0.0001 | 50.83% ± 4.00 | 46.8% ± 3.0 |
| Selected combination | 0.001 | 49.92% ± 4.26 | 46.9% ± 2.3 |
| Selected combination | 0.01 | 28.28% ± 2.97 | 26.4% ± 3.1 |

The [full grid](grid.csv) includes comparisons such as decay on versus off at
every augmentation setting and both starting points at the common rate.
The [per-run records](runs.csv) include the validation-selected epoch,
balanced accuracy, macro F1 and timing. [Selection](selection.json)
records which checkpoints were frozen before scoring.
