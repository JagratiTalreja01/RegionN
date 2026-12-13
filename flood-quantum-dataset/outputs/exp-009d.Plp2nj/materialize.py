"""Freeze all sample IDs, then materialize only the first three sorted folds."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from preprocessing import CAPS, COVERAGE, EVENTS, SEED, fit_standardizer, fold_roles, sample_rows, transform

OUT = Path(__file__).resolve().parent
DATA = OUT / "dataset-v1"
KEYS = ["patch_id", "scene_id", "event_id", "geography", "catalog_s1_datetime",
        "historical_split", "corrected_label"]


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def build():
    policy = json.loads((OUT / "preprocessing_config.json").read_text())
    assert policy["status"] == "frozen_for_pilot" and policy["minimum_region_pair_coverage"] == COVERAGE
    eligible = pd.read_parquet(DATA / "manifest.parquet").query("included").copy()
    assert set(eligible.event_id) == set(EVENTS)
    assert (eligible.groupby("event_id").corrected_label.nunique() == 2).all()
    all_features = pd.read_parquet(OUT / "policy_feature_diagnostics.parquet").set_index("patch_id")
    features = all_features.loc[eligible.patch_id, "p2"]
    eligible_raw = pd.DataFrame({"patch_id": features.index, "region8_raw": features.to_list()})
    eligible_raw.to_parquet(DATA / "eligible_region8_raw.parquet", index=False)
    fold_root = OUT / "folds"
    fold_root.mkdir()
    samples = {}
    assignments = []
    counts = []
    for outer, roles in fold_roles():
        samples[outer] = {}
        available_roles = {role: eligible[eligible.event_id.isin(events)] for role, events in roles.items()}
        for column in ["patch_id", "scene_id", "event_id", "geography", "catalog_s1_datetime"]:
            identifiers = [set(rows[column]) for rows in available_roles.values()]
            assert sum(map(len, identifiers)) == len(set.union(*identifiers)), (outer, column)
        for index, (role, events) in enumerate(roles.items()):
            directory = fold_root / f"outer-{outer:02d}" / role
            directory.mkdir(parents=True)
            available = available_roles[role]
            seed = np.random.SeedSequence([SEED, outer, index])
            selected = sample_rows(available, CAPS[role], seed)[KEYS].copy()
            selected.insert(0, "order", range(len(selected)))
            selected.insert(1, "role", role)
            selected.to_csv(directory / "sample_manifest.csv", index=False)
            samples[outer][role] = selected
            assignments.extend(dict(outer=outer, event_id=event, role=role) for event in events)
            for (event, label), n in available.groupby(["event_id", "corrected_label"]).size().items():
                subset = selected[(selected.event_id == event) & (selected.corrected_label == label)]
                assert len(subset) > 0
                counts.append(dict(outer=outer, role=role, event_id=event, label=label,
                                   available=n, selected=len(subset)))
    assert sorted(row["event_id"] for row in assignments if row["role"] == "evaluation") == list(EVENTS)
    assert sorted(row["event_id"] for row in assignments if row["role"] == "calibration") == list(EVENTS)
    pd.DataFrame(assignments).to_csv(OUT / "fold_assignments.csv", index=False)
    pd.DataFrame(counts).to_csv(OUT / "sample_counts.csv", index=False)
    manifest_paths = sorted(fold_root.glob("*/*/sample_manifest.csv"))
    hashes = {str(p.relative_to(OUT)): sha(p) for p in manifest_paths}
    (OUT / "frozen_sampling_sha256.json").write_text(json.dumps(hashes, indent=2))

    for outer in EVENTS[:3]:
        directory = fold_root / f"outer-{outer:02d}"
        raw = {role: np.stack(features.loc[rows.patch_id]) for role, rows in samples[outer].items()}
        assert all(np.isfinite(x).all() and x.shape[1] == 8 for x in raw.values())
        train_path = directory / "train/sample_manifest.csv"
        mean, std = fit_standardizer(raw["train"])
        stats = {"normalization_before_features": "none; raw physical-proxy inputs",
                 "standardization": {"mean": mean.tolist(), "std": std.tolist(), "ddof": 0,
                                     "fit_role": "train", "fit_rows": len(raw["train"]),
                                     "training_sample_manifest_sha256": sha(train_path),
                                     "raw_training_feature_sha256": hashlib.sha256(raw["train"].tobytes()).hexdigest()},
                 "shared_model_input": "Each model reads the same role-specific X.npy in manifest order."}
        (directory / "preprocessing_stats.json").write_text(json.dumps(stats, indent=2))
        for role, values in raw.items():
            transformed = transform(values, mean, std)
            labels = samples[outer][role].corrected_label.to_numpy(dtype=np.int8)
            np.save(directory / role / "X.npy", transformed, allow_pickle=False)
            np.save(directory / role / "y.npy", labels, allow_pickle=False)
            assert np.array_equal(np.load(directory / role / "X.npy", allow_pickle=False), transformed)
    print("Froze 27 sample manifests and materialized the first three sorted outer folds.")


if __name__ == "__main__":
    build()
