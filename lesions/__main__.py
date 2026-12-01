"""Command-line entry point for the same training and prediction code used by the app."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Few-shot HAM10000 study")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare", help="Download, verify and prepare the official data")
    train = commands.add_parser("train", help="Fit or reuse one candidate")
    train.add_argument("--model", choices=["metadata", "pretrained", "scratch"], required=True)
    train.add_argument("--shots", type=int, choices=[5, 10, 50], default=5)
    train.add_argument("--repeat", type=int, choices=range(5), default=0)
    train.add_argument("--setting", type=float, help="CNN learning rate or metadata C")
    train.add_argument("--condition", choices=["base", "no_flips", "extended", "no_decay"], default="base")
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--run-dir", type=Path, default=Path("runs/manual"))
    study = commands.add_parser("study", help="Resume a registered experiment batch")
    study.add_argument("--phase", choices=["core", "focused", "all"], default="all")
    study.add_argument("--repeat", type=int, choices=range(5))
    for command in ["freeze", "evaluate", "report"]:
        commands.add_parser(command)
    predict = commands.add_parser("predict", help="Predict seven class scores from a saved checkpoint")
    predict.add_argument("--checkpoint", type=Path, required=True)
    predict.add_argument("--image", type=Path)
    predict.add_argument("--age", type=float)
    predict.add_argument("--sex", default="unknown")
    predict.add_argument("--location", default="unknown")
    args = parser.parse_args()
    if args.command == "prepare":
        from .data import digest, prepare
        frame = prepare()
        print(f"Prepared {len(frame):,} corrected lesions.")
        for split, count in frame.split.value_counts().items():
            print(f"{split}: {count:,}")
        print(f"Manifest SHA-256: {digest(Path('data/manifest.csv'))}")
        return
    if args.command == "report":
        from .report import generate
        generate()
        return
    from . import study as protocol
    from . import models
    if args.command == "predict":
        import pandas as pd
        metadata = pd.DataFrame([{"age": args.age, "sex": args.sex, "localization": args.location}])
        image = protocol.rgb_image(args.image)[None] if args.image else None
        if models.checkpoint_model(args.checkpoint) != "metadata" and image is None:
            parser.error("Image checkpoints require --image.")
        scores = models.predict_batch(args.checkpoint, image, metadata)[0]
        print(json.dumps(dict(zip(models.CLASSES, map(float, scores))), indent=2))
        return
    dataset = protocol.Dataset()
    if args.command == "train":
        import math
        if args.epochs < 1 or (args.setting is not None and (not math.isfinite(args.setting) or args.setting <= 0)):
            parser.error("Epochs must be positive and setting must be positive and finite.")
        if args.model == "metadata" and args.condition != "base":
            parser.error("Metadata training uses the base condition.")
        setting = args.setting if args.setting is not None else (0.1 if args.model == "metadata" else 0.001)
        candidate = protocol.Candidate(args.model, args.shots, args.repeat, setting, args.condition, args.epochs)
        record, fitted = protocol.run_one(dataset, candidate, args.run_dir)
        print(f"{'Trained' if fitted else 'Reused'} {args.run_dir / candidate.key / 'model.pt'}")
        print(f"Validation balanced accuracy {record['val_balanced_accuracy']:.4f}")
    elif args.command == "study":
        batch = [c for c in protocol.candidates(args.phase) if args.repeat is None or c.repeat == args.repeat]
        count = 0
        for i, candidate in enumerate(batch, 1):
            record, fitted = protocol.run_one(dataset, candidate)
            count += int(fitted)
            print(f"[{i}/{len(batch)}] {candidate.key}  {'fit' if fitted else 'reused'}  "
                  f"validation {record['val_balanced_accuracy']:.4f}  {record['seconds']:.1f}s", flush=True)
        print(f"Completed {len(batch)} candidates, {count} new fits.")
    elif args.command == "freeze":
        frozen = protocol.freeze(dataset)
        print(f"Frozen {len(frozen['checkpoints'])} unique checkpoints.")
    elif args.command == "evaluate":
        print(f"Scored {protocol.evaluate(dataset)} new checkpoints.")


if __name__ == "__main__":
    main()
