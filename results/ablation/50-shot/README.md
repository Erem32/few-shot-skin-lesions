# 50-shot training settings

Every model used the same 50 labelled lesions per diagnosis within each of five repeats.
The plain model starts from random weights and uses no augmentation or weight decay.
All runs used ResNet-18, the original training and evaluation splits, and a 50-epoch budget.
Each checkpoint was chosen on validation. The plain rate sweep chose the common rate
of **0.0001** by mean validation balanced accuracy. At that rate we crossed both
starting points, both weight-decay settings, and five augmentation recipes. We then
retuned the validation-winning recipe across the same three learning rates.

The selected recipe was **pretrained**, augmentation **extended**, weight decay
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
| Plain baseline | 47.9% ± 2.1 | 43.6% ± 2.4 | — |
| Change only learning rate | 49.1% ± 2.6 | 45.7% ± 4.1 | +2.1 ± 4.4 |
| Add flips only | 53.3% ± 2.4 | 49.8% ± 2.2 | +4.1 ± 4.2 |
| Add quarter-turns only | 52.5% ± 2.4 | 48.1% ± 4.3 | +2.5 ± 3.5 |
| Add quarter-turns to flips | 53.0% ± 3.6 | 48.3% ± 2.6 | -1.5 ± 3.3 |
| Add lighting changes | 54.4% ± 1.9 | 50.6% ± 1.1 | +2.3 ± 2.1 |
| Add weight decay only | 49.1% ± 2.6 | 45.7% ± 4.1 | +0.0 ± 0.0 |
| Change only starting weights to ImageNet | 59.5% ± 2.9 | 55.0% ± 4.4 | +9.4 ± 5.0 |
| Turn on every change at the common rate | 64.1% ± 2.4 | 56.2% ± 2.5 | +10.5 ± 3.6 |
| Add decay to pretrained with extended augmentation | 64.1% ± 2.4 | 56.2% ± 2.5 | +0.0 ± 0.0 |
| Selected combination at common rate | 64.1% ± 2.4 | 56.2% ± 2.5 | +10.5 ± 3.6 |
| Selected combination after rate sweep | 64.1% ± 2.4 | 56.2% ± 2.5 | +12.6 ± 3.9 |

## Learning-rate sweep

The final rate is selected using the validation column. Test scores are shown
to assess that choice. A higher test score for a different rate does not change
the selection.

| Recipe | Learning rate | Validation balanced accuracy | Test balanced accuracy |
|---|---:|---:|---:|
| Plain setup | 0.0001 | 49.14% ± 2.57 | 45.7% ± 4.1 |
| Plain setup | 0.001 | 47.94% ± 2.13 | 43.6% ± 2.4 |
| Plain setup | 0.01 | 47.07% ± 3.04 | 45.1% ± 2.5 |
| Selected combination | 0.0001 | 64.13% ± 2.43 | 56.2% ± 2.5 |
| Selected combination | 0.001 | 58.18% ± 3.09 | 55.9% ± 2.6 |
| Selected combination | 0.01 | 48.44% ± 5.52 | 43.2% ± 6.4 |

The [full grid](grid.csv) includes comparisons such as decay on versus off at
every augmentation setting and both starting points at the common rate.
The [per-run records](runs.csv) include the validation-selected epoch,
balanced accuracy, macro F1 and timing. [Selection](selection.json)
records which checkpoints were frozen before scoring.
