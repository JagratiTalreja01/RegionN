"""Portable commands. None connect to IBM Quantum."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .circuits import GRIDS, circuit, observables, resource_counts
from .classical import estimator
from .folds import make_folds
from .labels import classify_patch
from .pooling import combine, eligibility, extract, proxies
from .preprocessing import fit_standardizer, transform


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("smoke")
    commands.add_parser("resources")
    prepare = commands.add_parser("pool")
    prepare.add_argument("arrays", type=Path)
    prepare.add_argument("output", type=Path)
    prepare.add_argument("--width", type=int, choices=GRIDS, default=8)
    folds = commands.add_parser("folds")
    folds.add_argument("catalog", type=Path)
    folds.add_argument("output_dir", type=Path)
    fit = commands.add_parser("classical")
    fit.add_argument("arrays", type=Path)
    fit.add_argument("--model", choices=["lr", "svm", "mlp"], required=True)
    fit.add_argument("--seed", type=int, default=0)
    probe = commands.add_parser("probe")
    probe.add_argument("arrays", type=Path)
    probe.add_argument("--method", choices=["statevector", "mps"], default="statevector")
    probe.add_argument("--kind", choices=["aligned", "legacy", "separable"], default="aligned")
    probe.add_argument("--scale", type=float, default=.25)
    probe.add_argument("--three-uploads", action="store_true", help="Three uploads, scale divided by three")
    args = parser.parse_args()
    if args.command == "smoke":
        probabilities = observables(circuit(np.zeros(8), np.zeros((3, 8, 3))))
        print(json.dumps({"z": probabilities[0].tolist(), "zz": probabilities[1].tolist()}))
    elif args.command == "resources":
        print(json.dumps([resource_counts(n) for n in GRIDS], indent=2))
    elif args.command == "pool":
        with np.load(args.arrays, allow_pickle=False) as data:
            sensors, valid, masks = data["sensors"], data["valid"], data["labels"]
            if sensors.ndim != 4 or sensors.shape[1:] != (6, 32, 32):
                raise ValueError("Expected aligned sensor arrays shaped (patches, 6, 32, 32)")
            if valid.shape != sensors.shape or valid.dtype != np.bool_ or masks.shape != (len(sensors), 32, 32):
                raise ValueError("Expected matching boolean sensor masks and signed label windows")
            counts, means, _ = extract(proxies(sensors, valid), *GRIDS[args.width])
            labels = [classify_patch(row).label for row in masks]
            keep = eligibility(counts, means) & np.asarray([y is not None for y in labels])
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, features=combine(means)[keep],
                                labels=np.asarray(labels, dtype=object)[keep].astype(int),
                                source_rows=np.flatnonzero(keep))
    elif args.command == "folds":
        catalog = pd.read_csv(args.catalog, dtype={"patch_id": str, "scene_id": str})
        args.output_dir.mkdir()
        for event, splits in make_folds(catalog):
            for role, frame in splits.items():
                frame.to_csv(args.output_dir / f"{event}-{role}.csv", index=False)
    elif args.command == "classical":
        with np.load(args.arrays, allow_pickle=False) as data:
            mu, sigma = fit_standardizer(data["train_x"])
            model = estimator(args.model, args.seed).fit(transform(data["train_x"], mu, sigma), data["train_y"])
            result = {}
            for split in ("calibration", "evaluation"):
                x = transform(data[split + "_x"], mu, sigma)
                p = model.decision_function(x) if args.model == "svm" else model.predict_proba(x)[:, 1]
                result[split + "_roc_auc"] = roc_auc_score(data[split + "_y"], p)
        print(json.dumps(result))
    elif args.command == "probe":
        uploads = (1, 2, 3) if args.three_uploads else (1,)
        with np.load(args.arrays, allow_pickle=False) as data:
            qc = circuit(data["features"], data["theta"], kind=args.kind,
                         scale=args.scale / len(uploads), uploads=uploads)
        z, zz = observables(qc, method=args.method)
        print(json.dumps({"z": z.tolist(), "zz": zz.tolist()}))


if __name__ == "__main__":
    main()
