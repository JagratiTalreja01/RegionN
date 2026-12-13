"""Build a versioned development-only patch manifest and diagnostic features."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import Resampling
from rasterio.windows import Window, bounds

from preprocessing import COVERAGE, Grid, align_sensor, historical_features, region_features
from src.io.readers import _reproject_to_match
from src.preprocess.region_features import compute_region8_features

OUT = Path(__file__).resolve().parent
DATA = OUT / "dataset-v1"
PREVIOUS = Path("outputs/exp-009c.q14yUz")
sys.path.insert(0, str(PREVIOUS.resolve()))
from label_policy import classify_patch

SCENES = Path("outputs/exp-009b.AvzP6l/scene_catalog.csv")
BANDS = {"S1Hand": (1, 2), "S2Hand": (2, 3, 4, 8)}
LEVELS = (1/128, .25, .5, .75, .9, 1.)


def grid(ds):
    return Grid(ds.shape, ds.transform, ds.crs)


def windows(array, offsets):
    return np.stack([array[..., r:r + 32, c:c + 32] for r, c in offsets])


def load_sensor(path, indexes, target, provenance, hashes, patches):
    with rasterio.open(path) as ds:
        source = grid(ds)
        values = ds.read(indexes)
        masks = ds.read_masks(indexes) > 0
        valid = masks & np.isfinite(values)
        for i, band in enumerate(indexes):
            provenance.append(dict(scene_id=patches.scene_id.iloc[0], event_id=int(patches.event_id.iloc[0]),
                                   raw_path=path, sha256=hashes[path], band=band, dtype=ds.dtypes[band - 1],
                                   width=ds.width, height=ds.height, crs=ds.crs.to_string(), resolution=repr(ds.res),
                                   affine=repr(tuple(ds.transform)), exact_label_grid=source == target,
                                   nodata=repr(ds.nodatavals[band - 1]),
                                   mask_flags=" ".join(flag.name for flag in ds.mask_flag_enums[band - 1]),
                                   metadata_invalid=int((~masks[i]).sum()),
                                   nan=int(np.isnan(values[i]).sum()), inf=int(np.isinf(values[i]).sum()),
                                   valid_zero=int(((values[i] == 0) & valid[i]).sum()),
                                   masked_zero=int(((values[i] == 0) & ~masks[i]).sum())))
        aligned, aligned_valid = zip(*(align_sensor(v, m, source, target) for v, m in zip(values, masks)))
        legacy = _reproject_to_match(values.astype(np.float32), source.transform, source.crs,
                                     target.shape, target.transform, target.crs, Resampling.bilinear)
        return np.stack(aligned), np.stack(aligned_valid), legacy


def main():
    assert not (DATA / "manifest.parquet").exists()
    hashes = json.loads((OUT / "verified_input_sha256.json").read_text())
    audit = pd.read_parquet(PREVIOUS / "patch_audit.parquet")
    catalog = pd.read_csv(SCENES).set_index("scene_id")
    replay = pd.read_csv(PREVIOUS / "feature_input_comparison.csv", usecols=["patch_id"])
    archived = pd.concat([pd.read_parquet(f"data/processed/quantum_region8/{split}_quantum.parquet",
                                         columns=["patch_id", "region8"])
                          for split in ("train", "val")]).set_index("patch_id")
    replay = archived.loc[replay.patch_id]
    provenance, chunks, diagnostics, replay_results = [], [], [], []
    examples = {}
    assert set(audit.split) == {"train", "val"} and len(audit) == 70179 and audit.patch_id.is_unique
    for scene, patches in audit.groupby("scene_id", sort=True):
        sc = catalog.loc[scene]
        assert set(patches.split) == {sc.official_split} and set(patches.event_id) == {sc.event_id}
        offsets = list(zip(patches.row, patches.col))
        try:
            paths = [str(sc[f"{band}_local"]) for band in (*BANDS, "LabelHand")]
            with rasterio.open(paths[-1]) as ds:
                label_grid = grid(ds)
                label = ds.read(1)
                assert ds.crs.to_string() == sc.crs == "EPSG:4326" and label.dtype.kind == "i"
                assert label_grid.shape == (512, 512)
                assert np.allclose(ds.bounds, sc[["west", "south", "east", "north"]].astype(float), atol=1e-10, rtol=0)
                provenance.append(dict(scene_id=scene, event_id=int(sc.event_id), raw_path=paths[-1],
                                       sha256=hashes[paths[-1]], band=1, dtype=ds.dtypes[0],
                                       width=ds.width, height=ds.height, crs=ds.crs.to_string(),
                                       resolution=repr(ds.res), affine=repr(tuple(ds.transform)),
                                       exact_label_grid=True, nodata=repr(ds.nodata),
                                       mask_flags=" ".join(flag.name for flag in ds.mask_flag_enums[0])))
        except (OSError, rasterio.errors.RasterioIOError) as exc:
            raise RuntimeError(f"Cannot open source label for {scene}, patches {patches.patch_id.tolist()}") from exc
        annotation = []
        for p, raw in zip(patches.itertuples(index=False), windows(label, offsets)):
            assert 0 <= p.row <= 480 and 0 <= p.col <= 480 and p.row % 32 == p.col % 32 == 0
            assert p.patch_id == f"{scene}_{p.row}_{p.col}"
            result = classify_patch(raw)
            no_support_gate = classify_patch(raw, min_valid=0) if result.status == "insufficient_valid" else result
            expected = None if pd.isna(p.corrected_binary_label) else int(p.corrected_binary_label)
            assert no_support_gate.label == expected and result.valid == p.valid and result.water == p.water
            assert result.nodata == p.nodata and result.non_water == p.non_water and result.total == p.total
            assert (pd.isna(p.water_fraction) and result.water_fraction is None) or result.water_fraction == p.water_fraction
            assert result.valid_fraction == p.valid_fraction
            annotation.append(result)
        base = pd.DataFrame(dict(patch_id=patches.patch_id, scene_id=scene, event_id=int(sc.event_id),
                                 geography=sc.event_location, historical_split=sc.official_split,
                                 catalog_s1_datetime=sc.catalog_datetime, event_s2_date=sc.event_s2_date,
                                 chip_id=sc.chip_id, row=patches.row, col=patches.col, crs=sc.crs,
                                 s1_source=paths[0], s2_source=paths[1], label_source=paths[2],
                                 raw_artifact_location=[f"{scene}|r={r}|c={c}|height=32|width=32" for r, c in offsets],
                                 archived_label=patches.archived_binary_label,
                                 corrected_label=[r.label for r in annotation],
                                 annotation_status=[r.status for r in annotation],
                                 annotation_eligible=[r.label is not None for r in annotation],
                                 total_pixels=patches.total, valid_label_pixels=patches.valid,
                                 water_pixels=patches.water, non_water_pixels=patches.non_water,
                                 nodata_label_pixels=patches.nodata, water_fraction=patches.water_fraction,
                                 valid_annotation_fraction=patches.valid_fraction))
        base[["west", "south", "east", "north"]] = [
            bounds(Window(c, r, 32, 32), label_grid.transform) for r, c in offsets]
        try:
            raw, masks, legacy = [np.concatenate(parts) for parts in zip(*[
                load_sensor(path, indexes, label_grid, provenance, hashes, patches)
                for path, indexes in zip(paths, BANDS.values())])]
        except (OSError, rasterio.errors.RasterioIOError) as exc:
            base["included"] = False
            base["exclusion_reason"] = f"unresolved_sensor: {exc}"
            chunks.append(base)
            continue
        sensor_patches, mask_patches, legacy_patches = (windows(x, offsets) for x in (raw, masks, legacy))
        p1, p1_gate, optical_fill, sar_fill = historical_features(legacy_patches)
        p2, optical, radar = region_features(sensor_patches, mask_patches)
        p1_finite = np.isfinite(p1).all(axis=1)
        p2_finite = np.isfinite(p2).all(axis=1)
        minimum = np.minimum(optical.min(axis=1), radar.min(axis=1))
        base["p1_eligible"] = p1_gate & p1_finite
        base["p1_optical_nonfinite_filled"] = optical_fill
        base["p1_sar_nonfinite_filled"] = sar_fill
        base["p1_nonfinite_filled"] = optical_fill | sar_fill
        base["optical_invalid_fraction"] = 1 - optical.mean(axis=1)
        base["sar_invalid_fraction"] = 1 - radar.mean(axis=1)
        base["minimum_regional_coverage"] = minimum
        base["p2_finite"] = p2_finite
        base["included"] = base.annotation_eligible & (minimum >= COVERAGE) & p2_finite
        base["exclusion_reason"] = np.select(
            [~base.annotation_eligible, minimum < COVERAGE, ~p2_finite],
            [base.annotation_status, "insufficient_sensor_coverage", "nonfinite_p2"], default="")
        for i, band in enumerate(("VV", "VH", "B2", "B3", "B4", "B8")):
            base[f"{band}_invalid_fraction"] = 1 - mask_patches[:, i].mean(axis=(1, 2))
        for i in range(8):
            base[f"optical_coverage_r{i}"] = optical[:, i]
            base[f"sar_coverage_r{i}"] = radar[:, i]
        features = pd.DataFrame(dict(patch_id=base.patch_id, p1=list(p1), p2=list(p2),
                                     p1_finite=p1_finite, p2_finite=p2_finite))
        diagnostics.append(features)
        chunks.append(base)

        for i, patch_id in enumerate(base.patch_id):
            if patch_id in replay.index:
                actual = compute_region8_features(legacy_patches[i])
                expected = np.asarray(replay.at[patch_id, "region8"])
                assert np.array_equal(actual, expected), patch_id
                assert np.allclose(actual, p1[i], rtol=0, atol=1e-6), patch_id
                replay_results.append(dict(patch_id=patch_id, exact_original=True,
                                           batched_max_abs_delta=float(np.max(np.abs(actual - p1[i])))))
        for kind, selector in {
            "complete": base.included & (minimum == 1),
            "retained_partial": base.included & (minimum < 1),
            "excluded_sensor": base.exclusion_reason == "insufficient_sensor_coverage"
        }.items():
            indices = np.flatnonzero(selector)
            if kind not in examples and len(indices):
                i = indices[0]
                r, c = offsets[i]
                examples[kind] = (str(base.patch_id.iloc[i]), sensor_patches[i], mask_patches[i], label[r:r+32, c:c+32])

    manifest = pd.concat(chunks, ignore_index=True).sort_values("patch_id").reset_index(drop=True)
    manifest["corrected_label"] = manifest.corrected_label.astype("Int8")
    assert len(manifest) == 70179 and manifest.patch_id.is_unique and manifest.annotation_eligible.sum() == 56198
    manifest.to_parquet(DATA / "manifest.parquet", index=False)
    manifest.loc[~manifest.included, ["patch_id", "scene_id", "event_id", "historical_split",
                                     "annotation_status", "exclusion_reason"]].to_csv(DATA / "exclusions.csv", index=False)
    pd.DataFrame(provenance).to_csv(DATA / "source_rasters.csv", index=False)
    results = pd.DataFrame(replay_results)
    assert len(results) == 90
    results.to_csv(OUT / "legacy_replay.csv", index=False)
    pd.concat(diagnostics, ignore_index=True).to_parquet(OUT / "policy_feature_diagnostics.parquet", index=False)
    for kind, (patch, sensor, mask, label) in examples.items():
        np.savez_compressed(OUT / f"example_{kind}.npz", patch_id=patch, sensor=sensor, mask=mask, label=label)
    annotated = manifest[manifest.annotation_eligible]
    sensitivity = []
    for threshold in LEVELS:
        retain = annotated[(annotated.minimum_regional_coverage >= threshold) & annotated.p2_finite]
        for event, count in retain.groupby(["event_id", "corrected_label"]).size().items():
            sensitivity.append({"cutoff": threshold, "event_id": event[0], "label": event[1], "retained": count})
    pd.DataFrame(sensitivity).to_csv(OUT / "sensor_threshold_sensitivity.csv", index=False)
    print(manifest.exclusion_reason.replace("", "included").value_counts().to_string())
    assert not manifest.exclusion_reason.str.startswith("unresolved").any()


if __name__ == "__main__":
    main()
