"""Command-line interface for data generation, training, and evaluation."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from infraguard.config import DEFAULT_DATA_PATH, DEFAULT_MODEL_PATH
from infraguard.data import generate_synthetic_data, save_data
from infraguard.model import (
    evaluate_predictions,
    load_model,
    predict_batch,
    train_model,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="infraguard",
        description="InfraGuard AI energy anomaly detection toolkit.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    generate = commands.add_parser("generate", help="Generate synthetic energy data.")
    generate.add_argument("--output", default=str(DEFAULT_DATA_PATH))
    generate.add_argument("--days", type=int, default=45)
    generate.add_argument("--sites", type=int, default=4)
    generate.add_argument("--seed", type=int, default=42)

    train = commands.add_parser("train", help="Train an Isolation Forest model.")
    train.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    train.add_argument("--model", default=str(DEFAULT_MODEL_PATH))
    train.add_argument("--contamination", type=float, default=0.03)

    evaluate = commands.add_parser("evaluate", help="Evaluate against synthetic labels.")
    evaluate.add_argument("--data", default=str(DEFAULT_DATA_PATH))
    evaluate.add_argument("--model", default=str(DEFAULT_MODEL_PATH))

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.command == "generate":
        data = generate_synthetic_data(args.days, args.sites, args.seed)
        destination = save_data(data, args.output)
        print(f"Generated {len(data)} rows: {destination}")
    elif args.command == "train":
        data = pd.read_csv(args.data)
        artifact = train_model(data, args.model, args.contamination)
        print(
            f"Trained {artifact['model_name']} v{artifact['version']} "
            f"on {len(data)} readings. Saved: {args.model}"
        )
    elif args.command == "evaluate":
        data = pd.read_csv(args.data)
        artifact = load_model(args.model)
        predictions = predict_batch(data, artifact)
        metrics = evaluate_predictions(predictions, data)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
