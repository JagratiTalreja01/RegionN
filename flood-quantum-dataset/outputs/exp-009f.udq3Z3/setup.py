"""Materialize and verify immutable nine-fold data and pilot reuse."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
D = OUT.parent / "exp-009d.Plp2nj"
E = OUT.parent / "exp-009e.b5Wgq7"
sys.path.insert(0, str(D))
from preprocessing import CAPS, EVENTS, SEED, fit_standardizer, fold_roles, sample_rows, transform
ROLES = ("train", "calibration", "evaluation")
NAMES = ("Ghana", "India", "Cambodia", "Nigeria", "Pakistan", "Paraguay", "Somalia", "Spain", "USA")


def sha(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2)


def check(directory):
    output = {}
    for line in (directory/"SHA256SUMS").read_text().splitlines():
        digest, rel = line.split(maxsplit=1)
        path = directory / rel
        assert sha(path) == digest, path
        output[str(path)] = digest
    return output


def main():
    checked = {**check(D), **check(E)}
    verified = json.loads((E/"verification_pre_fit.json").read_text())
    for path, digest in {**verified["inputs"], **verified["sources"]}.items():
        assert sha(path) == digest, path
        checked[path] = digest
    config = json.loads((E/"config.json").read_text())
    assert config["seed"] == 7
    config["folds"] = {str(event): [roles["calibration"][0], name]
                       for (event, roles), name in zip(fold_roles(), NAMES)}
    config["seeds"] = [7, 0, 42, 21, 123]
    config["parallelism"] = "Eight serial-equivalent workers maximum; one thread per worker for BLAS/OpenMP/MKL/NumExpr. Seed 7 first for deterministic classical reuse."
    config["C1_to_C5"] = "Exactly one fit per fold via seed-7 group (original estimator random states); reuse exact outputs across the other seeds."
    config["C6"] = "Override random_state only for the five training seeds."
    config["endpoint"] += " Average seeds within event, then equal event weighting across the nine events."
    config["threshold"] = config["threshold"].replace("all folds", "all event/seed pairs")
    dump(OUT/"config.json", config)
    (OUT/"config.sha256").write_text(sha(OUT/"config.json")+"  config.json\n")
    ann = json.loads((D/"preprocessing_config.json").read_text())
    assert ann["minimum_region_pair_coverage"] == .5 and ann["primary_policy"] == "P2"
    assert ann["annotation"] == {"minimum_valid_fraction": .9, "positive_water_fraction_gte": .1,
                                 "negative_water_fraction_lte": .01}
    manifest = pd.read_parquet(D/"dataset-v1/manifest.parquet").query("included").copy()
    assert len(manifest) == 56178 and manifest.patch_id.is_unique
    assert set(manifest.historical_split) == {"train", "val"} and set(manifest.event_id) == set(EVENTS)
    assert (manifest.groupby("event_id").corrected_label.nunique() == 2).all()
    assert manifest.annotation_eligible.all() and (manifest.valid_annotation_fraction >= .9).all()
    assert (manifest.minimum_regional_coverage >= .5).all() and manifest.p2_finite.all()
    assert (manifest.loc[manifest.corrected_label == 1, "water_fraction"] >= .1).all()
    assert (manifest.loc[manifest.corrected_label == 0, "water_fraction"] <= .01).all()
    raw = pd.read_parquet(D/"dataset-v1/eligible_region8_raw.parquet").set_index("patch_id")
    assert raw.index.is_unique and set(raw.index) == set(manifest.patch_id)
    frozen = json.loads((D/"frozen_sampling_sha256.json").read_text())
    roster = manifest.set_index("patch_id")
    materialized, sample_counts = {}, []
    for outer, roles in fold_roles():
        path = Path(f"folds/outer-{outer:02d}")
        target = OUT/path
        target.mkdir(parents=True)
        original = D/path
        pieces = {}
        for i, (role, events) in enumerate(roles.items()):
            dest = target/role
            dest.mkdir()
            source = original/role/"sample_manifest.csv"
            assert sha(source) == frozen[str(source.relative_to(D))]
            selected = pd.read_csv(source)
            available = manifest[manifest.event_id.isin(events)]
            reconstructed = sample_rows(available, CAPS[role], np.random.SeedSequence([SEED, outer, i]))
            np.testing.assert_array_equal(selected.patch_id, reconstructed.patch_id)
            np.testing.assert_array_equal(selected.corrected_label, roster.loc[selected.patch_id, "corrected_label"])
            np.testing.assert_array_equal(selected.order, np.arange(len(selected)))
            assert len(selected) == CAPS[role] and selected.patch_id.is_unique
            assert set(selected.event_id) == set(events)
            shutil.copyfile(source, dest/"sample_manifest.csv")
            values = np.stack(raw.loc[selected.patch_id, "region8_raw"])
            pieces[role] = selected, values
            for (event, label), group in available.groupby(["event_id", "corrected_label"]):
                count = ((selected.event_id == event) & (selected.corrected_label == label)).sum()
                sample_counts.append(dict(outer=outer, role=role, event_id=event, label=label,
                                          available=len(group), selected=int(count)))
        for col in ("patch_id","scene_id","event_id","geography","catalog_s1_datetime"):
            sets = [set(s[col]) for s,_ in pieces.values()]
            assert sum(map(len, sets)) == len(set.union(*sets)), (outer,col)
        mu, sd = fit_standardizer(pieces["train"][1])
        base_stats = {"mean":mu.tolist(),"std":sd.tolist(),"ddof":0,"fit_role":"train","fit_rows":4000,
                      "training_sample_manifest_sha256":sha(target/"train/sample_manifest.csv"),
                      "raw_training_feature_sha256":hashlib.sha256(pieces["train"][1].tobytes()).hexdigest()}
        if outer in EVENTS[:3]:
            original_stats = original/"preprocessing_stats.json"
            assert json.loads(original_stats.read_text())["standardization"] == base_stats
            shutil.copyfile(original_stats,target/"preprocessing_stats.json")
        else:
            dump(target/"preprocessing_stats.json", {"standardization":base_stats,"normalization_before_features":"none; raw physical-proxy inputs"})
        for role,(rows, values) in pieces.items():
            x = transform(values,mu,sd)
            y = rows.corrected_label.to_numpy(dtype=np.int8)
            assert x.shape==(CAPS[role],8) and np.isfinite(x).all()
            if outer in EVENTS[:3]:
                for artifact, expected in (("X.npy",x),("y.npy",y)):
                    source = original/role/artifact
                    np.testing.assert_array_equal(np.load(source,allow_pickle=False),expected)
                    shutil.copyfile(source,target/role/artifact)
                    assert sha(source)==sha(target/role/artifact)
            else:
                np.save(target/role/"X.npy",x,allow_pickle=False)
                np.save(target/role/"y.npy",y,allow_pickle=False)
        for file in target.rglob("*"):
            if file.is_file():
                materialized[str(file.relative_to(OUT))]=sha(file)
    dump(OUT/"frozen_inputs.json",materialized)
    dump(OUT/"upstream_sha256.json",checked)
    pd.DataFrame(sample_counts).to_csv(OUT/"sample_counts.csv",index=False)
    shutil.copyfile(D/"fold_assignments.csv", OUT/"fold_assignments.csv")
    print("Verified pilot and corrected cohort; froze all nine matched arrays and manifests.",flush=True)


if __name__ == "__main__":
    main()
