# Five-shot training settings

Every model used the same five labelled lesions per diagnosis within each of five repeats.
The plain model starts from random weights and uses no augmentation or weight decay.
All runs used ResNet-18, the original training and evaluation splits, and a 50-epoch budget.
Each checkpoint was chosen on validation. The plain rate sweep chose the common rate
of **0.0001** by mean validation balanced accuracy. At that rate we crossed both
starting points, both weight-decay settings, and five augmentation recipes. We then
retuned the validation-winning recipe across the same three learning rates.

The selected recipe was **pretrained**, augmentation **extended**, weight decay
**off**, and learning rate **0.001**.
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
| Plain baseline | 32.3% ± 2.3 | 29.8% ± 4.3 | — |
| Change only learning rate | 35.8% ± 6.2 | 30.4% ± 4.5 | +0.6 ± 2.0 |
| Add flips only | 37.5% ± 4.5 | 32.7% ± 4.5 | +2.3 ± 2.6 |
| Add quarter-turns only | 38.4% ± 3.8 | 32.5% ± 3.5 | +2.1 ± 2.8 |
| Add quarter-turns to flips | 38.3% ± 3.7 | 33.5% ± 4.1 | +0.8 ± 1.6 |
| Add lighting changes | 39.9% ± 1.9 | 34.8% ± 3.1 | +1.2 ± 2.0 |
| Add weight decay only | 35.8% ± 6.2 | 30.4% ± 4.5 | +0.0 ± 0.0 |
| Change only starting weights to ImageNet | 39.2% ± 2.7 | 34.5% ± 1.3 | +4.1 ± 5.2 |
| Turn on every change at the common rate | 43.7% ± 4.6 | 40.9% ± 4.5 | +10.5 ± 3.9 |
| Add decay to pretrained with extended augmentation | 43.7% ± 4.6 | 40.9% ± 4.5 | +0.0 ± 0.0 |
| Selected combination at common rate | 43.7% ± 4.6 | 40.9% ± 4.5 | +10.5 ± 3.9 |
| Selected combination after rate sweep | 43.7% ± 3.6 | 38.1% ± 1.8 | +8.3 ± 5.5 |

## Learning-rate sweep

The final rate is selected using the validation column. Test scores are shown
to assess that choice. A higher test score for a different rate does not change
the selection.

| Recipe | Learning rate | Validation balanced accuracy | Test balanced accuracy |
|---|---:|---:|---:|
| Plain setup | 0.0001 | 35.79% ± 6.23 | 30.4% ± 4.5 |
| Plain setup | 0.001 | 32.33% ± 2.31 | 29.8% ± 4.3 |
| Plain setup | 0.01 | 27.43% ± 1.28 | 25.2% ± 2.1 |
| Selected combination | 0.0001 | 43.71% ± 4.59 | 40.9% ± 4.5 |
| Selected combination | 0.001 | 43.73% ± 3.61 | 38.1% ± 1.8 |
| Selected combination | 0.01 | 24.16% ± 0.83 | 23.1% ± 2.1 |

The [full grid](grid.csv) includes comparisons such as decay on versus off at
every augmentation setting and both starting points at the common rate.
The [per-run records](runs.csv) include the validation-selected epoch,
balanced accuracy, macro F1 and timing. [Selection](selection.json)
records which checkpoints were frozen before scoring.
