# Few-shot dermoscopy on HAM10000

How much does ImageNet pretraining help when a lesion classifier has just 5, 10 or 50 labelled examples per class? This study compares two ResNet-18 initialisations and a logistic regression baseline, then tests augmentation and weight decay with matched training sets.

The project covers the full path from raw data to a usable model: checksum-verified data preparation with duplicate-aware splits, a resumable 165-fit experiment, a frozen test evaluation, and a Streamlit app for training, browsing results and prediction.

## Results

Test balanced accuracy (%) on 1,487 held-out lesions, mean ± standard deviation over five repeats. Uniform random guessing averages about 14.3%.

| Model | 5 per class | 10 per class | 50 per class |
|---|---:|---:|---:|
| ResNet-18, ImageNet weights | 39.9 ± 2.6 | 44.7 ± 3.2 | 56.4 ± 2.7 |
| ResNet-18, random weights | 32.7 ± 4.5 | 40.3 ± 2.6 | 49.9 ± 2.3 |
| Logistic regression on age, sex and location | 28.1 ± 2.3 | 30.1 ± 3.0 | 34.3 ± 1.3 |

Pretraining improved test balanced accuracy by 7.2, 4.3 and 6.5 percentage points at 5, 10 and 50 labels per class, respectively. Data: [summary](results/summary.csv), [paired comparisons](results/paired.csv), [per-lesion predictions](results/predictions).

## Project structure

| Path | Contents |
|---|---|
| `app.py` | Streamlit app with Train, Study results and Predict views |
| `lesions/data.py` | Download, checksum verification, duplicate merging and split manifest |
| `lesions/models.py` | ResNet-18 and metadata models, augmentation, training and prediction |
| `lesions/study.py` | Experiment grid, resumable runs, checkpoint selection and test evaluation |
| `lesions/report.py` | Metrics, paired comparisons and charts from saved predictions |
| `lesions/ablation*.py` | Follow-up comparisons of training settings |
| `results/` | Split manifest, predictions and metrics |
| `tests/` | Unit tests for splits, augmentation and restart behaviour |

## Run on Windows

From the project directory, create the environment and install the CUDA 12.8 build. For CPU-only inference, use the CPU PyTorch index instead of `cu128`.

```powershell
py -3.13 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
& $python -m pip install -r requirements.txt
& $python -m pip check
& $python -c "import torch; t=torch.arange(3,device='cuda:0'); print(torch.cuda.get_device_name(t.device),torch.version.cuda,(t*t).sum().item())"
```

Verified with Python 3.13.1, PyTorch 2.10.0+cu128 and an NVIDIA RTX 4070. The GPU check prints `12.8 5` after the device name.

## Train and demonstrate

```powershell
& $python -m lesions prepare
& $python -m streamlit run app.py --server.address 127.0.0.1
```

Data preparation downloads about 2.8 GB from Harvard Dataverse. Keep the unpacked data and model checkpoints local. To demonstrate inference, choose a HAM10000 validation image or upload a dermoscopic image on the **Predict** screen. With the dataset absent, download `demo.pt` from the [release](https://github.com/Erem32/few-shot-skin-lesions/releases/tag/v1.0.0), place it at `models/demo.pt`, and use the upload option. Scores describe the model output for seven categories and are for research use.

```powershell
& $python -m lesions train --model pretrained --shots 5 --epochs 5
& $python -m lesions predict --checkpoint models/demo.pt --image path/to/dermoscopy.jpg
```

## Reproduce the experiments

```powershell
& $python -m unittest discover -s tests -v
& $python -m lesions study --phase all
& $python -m lesions freeze
& $python -m lesions evaluate
& $python -m lesions report
```

After an interruption, repeat the study command. Each finished candidate has a `fit.json` completion record under `runs/study`. The selection file freezes test checkpoints using validation records. The report command rebuilds CSV metrics and saves charts in `results/figures`.

## Training-settings follow-up

The follow-up at [5](results/ablation/README.md), [10](results/ablation/10-shot/README.md),
and [50](results/ablation/50-shot/README.md) photos per class starts with
random weights, no image augmentation, and no weight decay. It shows a
learning-rate sweep, matched changes to each setting, and the final
combination selected on validation. The report includes the full grid of
tested recipes and per-run scores.

```powershell
& $python -m lesions.ablation
& $python -m lesions.ablation --shots 10
& $python -m lesions.ablation --shots 50
& $python -m lesions.ablation_decay
& $python -m lesions.ablation_figures
```

Training resumes completed candidates in `runs/ablation`. The figures
command rebuilds the follow-up CSV summaries and charts from the saved scores. The follow-up
reuses the original test split, and its test comparisons are exploratory.

## Dataset attribution

HAM10000 is available under CC BY-NC 4.0. The split uses dataset version 4.0 and the 18 known duplicate pairs identified by Abhishek, Jain and Hamarneh. [HAM10000 dataset and terms](https://doi.org/10.7910/DVN/DBW86T) · [Duplicate audit](https://doi.org/10.1038/s41597-025-04382-5)
