"""Check weight decay at the fixed 0.001 rate used by the plain reference."""

import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .ablation import DEFAULT_RATE, RESULTS, RUNS, group
from .study import Dataset, evaluate, run_one, save_csv, save_json
from .models import CLASSES


def main():
    dataset = Dataset()
    rows = []
    for shots in (5, 10, 50):
        directory = RUNS if shots == 5 else RUNS / f"{shots}-shot"
        test_directory = directory / "decay-check"
        test_directory.mkdir(parents=True, exist_ok=True)
        records = {}
        for enabled in (False, True):
            for candidate in group(("scratch", "none", enabled), DEFAULT_RATE, shots):
                record, _ = run_one(dataset, candidate, directory)
                records[candidate.key] = (enabled, record)
        selection = dict(manifest_sha256=dataset.manifest_hash, images_sha256=dataset.images_hash,
                         trainer_sha256=dataset.trainer_hash, classes=list(CLASSES),
                         checkpoints={key: record["checkpoint_sha256"] for key, (_, record) in records.items()})
        save_json(test_directory / "selection.json", selection)
        print(f"{shots} photos per diagnosis: scored {evaluate(dataset, directory, test_directory)} checkpoints",
              flush=True)
        for key, (enabled, record) in records.items():
            path = test_directory / "predictions" / f"{key}.csv"
            frame = pd.read_csv(path)
            rows.append(dict(shots=shots, repeat=record["config"]["repeat"], key=key, decay=enabled,
                             validation=record["val_balanced_accuracy"],
                             test=balanced_accuracy_score(frame.dx, frame.predicted)))
    save_csv(pd.DataFrame(rows), RESULTS / "decay_check.csv")


if __name__ == "__main__":
    main()
