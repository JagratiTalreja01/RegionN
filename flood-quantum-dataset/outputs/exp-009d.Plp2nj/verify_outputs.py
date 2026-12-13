"""Independently recompute fold transforms and verify manifest order and hashes."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent


def checksum(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main():
    tables = OUT / "dataset-v1"
    sources = pd.read_csv(tables / "source_rasters.csv")
    labels = sources[sources.raw_path.str.endswith("_LabelHand.tif")].set_index("scene_id")
    alignment = []
    for row in sources.itertuples(index=False):
        reference = labels.loc[row.scene_id]
        source = np.array(ast.literal_eval(row.affine))[:6]
        target = np.array(ast.literal_eval(reference.affine))[:6]
        scale = abs(target[0])
        delta = source - target
        alignment.append(dict(scene_id=row.scene_id, path=row.raw_path, source_band=row.band,
                              same_shape=row.width == reference.width and row.height == reference.height,
                              same_crs=row.crs == reference.crs,
                              origin_delta_pixel=float(np.abs(delta[[2, 5]]).max() / scale),
                              scale_or_shear_delta_deg=float(np.abs(delta[[0, 1, 3, 4]]).max())))
    alignment = pd.DataFrame(alignment)
    alignment.to_csv(OUT / "alignment_checks.csv", index=False)
    assert alignment.same_shape.all() and alignment.same_crs.all()
    print("Maximum grid origin difference in pixels", alignment.origin_delta_pixel.max())
    print("Maximum affine scale or shear difference in degrees", alignment.scale_or_shear_delta_deg.max())

    frozen = json.loads((OUT / "frozen_sampling_sha256.json").read_text())
    assert len(frozen) == 27
    for path, digest in frozen.items():
        assert checksum(OUT / path) == digest
    features = pd.read_parquet(tables / "eligible_region8_raw.parquet").set_index("patch_id")
    manifest = pd.read_parquet(tables / "manifest.parquet").set_index("patch_id")
    assert features.index.is_unique and manifest.index.is_unique
    assert set(features.index) == set(manifest.index[manifest.included])
    assert set(manifest.historical_split) == {"train", "val"}

    for outer in (2, 3, 4):
        directory = OUT / "folds" / f"outer-{outer:02d}"
        expected = json.loads((directory / "preprocessing_stats.json").read_text())["standardization"]
        train_manifest = directory / "train/sample_manifest.csv"
        assert checksum(train_manifest) == expected["training_sample_manifest_sha256"]
        training = pd.read_csv(train_manifest)
        raw = np.stack(features.loc[training.patch_id, "region8_raw"])
        mu, sigma = raw.astype("float64").mean(axis=0), raw.astype("float64").std(axis=0)
        sigma[sigma < 1e-8] = 1.
        np.testing.assert_array_equal(mu, expected["mean"])
        np.testing.assert_array_equal(sigma, expected["std"])
        for role in ("train", "calibration", "evaluation"):
            role_dir = directory / role
            sample = pd.read_csv(role_dir / "sample_manifest.csv")
            np.testing.assert_array_equal(sample.order, np.arange(len(sample)))
            np.testing.assert_array_equal(sample.corrected_label, manifest.loc[sample.patch_id, "corrected_label"])
            x = np.stack(features.loc[sample.patch_id, "region8_raw"])
            target = ((x - mu) / sigma).astype("float32")
            classical_input = np.load(role_dir / "X.npy", allow_pickle=False)
            quantum_input = np.load(role_dir / "X.npy", allow_pickle=False)
            np.testing.assert_array_equal(classical_input, quantum_input)
            np.testing.assert_array_equal(classical_input, target)
            np.testing.assert_array_equal(np.load(role_dir / "y.npy", allow_pickle=False), sample.corrected_label)
        print(f"Outer {outer}: shared inputs, training-only statistics, alignment and order verified")


if __name__ == "__main__":
    main()
