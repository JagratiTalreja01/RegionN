"""Experimental Region8 sensor validity, grouped sampling, and fold transformations."""
from dataclasses import dataclass

import numpy as np
from rasterio.warp import Resampling, reproject

EPS = 1e-6
COVERAGE = 0.50
EVENTS = (2, 3, 4, 5, 6, 7, 8, 9, 11)
CAPS = {"train": 4000, "calibration": 2000, "evaluation": 2000}
SEED = 0


@dataclass(frozen=True)
class Grid:
    shape: tuple
    transform: object
    crs: object


def align_sensor(values, source_valid, source, target):
    """Bilinear interpolation with explicit missing values. Preserve a valid zero."""
    valid = source_valid & np.isfinite(values)
    source_values = np.where(valid, values, np.nan).astype(np.float32)
    if source == target:
        return source_values, valid
    target_values = np.full(target.shape, np.nan, dtype=np.float32)
    reproject(source_values, target_values, src_transform=source.transform, src_crs=source.crs,
              dst_transform=target.transform, dst_crs=target.crs, src_nodata=np.nan, dst_nodata=np.nan,
              init_dest_nodata=True, resampling=Resampling.bilinear)
    return target_values, np.isfinite(target_values)


def regions(patches):
    """N x 32 x 32 to N x 8 x 128, row-major over the 4 x 2 grid."""
    return patches.reshape(-1, 4, 8, 2, 16).transpose(0, 1, 3, 2, 4).reshape(-1, 8, 128)


def region_features(sensors, valid):
    """Original pixel proxies, with sensor-pair means over valid observations only."""
    vv, vh, green, nir = (sensors[:, i] for i in (0, 1, 3, 5))
    sar_valid = valid[:, 0] & valid[:, 1] & np.isfinite(vv) & np.isfinite(vh)
    optical_valid = valid[:, 3] & valid[:, 5] & np.isfinite(green) & np.isfinite(nir)
    with np.errstate(invalid="ignore", divide="ignore"):
        denom = green + nir
        ndwi = (green - nir) / np.where(np.abs(denom) < EPS, EPS, denom)
        sar = np.log(np.abs(vv) + EPS) - np.log(np.abs(vh) + EPS)

    def summarize(values, mask):
        valid_regions = regions(mask)
        counts = valid_regions.sum(axis=2)
        sums = np.where(valid_regions, regions(values), 0).sum(axis=2, dtype=np.float64)
        mean = np.divide(sums, counts, where=counts > 0, out=np.full_like(sums, np.nan))
        return mean, counts / 128

    optical, optical_coverage = summarize(ndwi, optical_valid)
    radar, sar_coverage = summarize(sar, sar_valid)
    return (optical + .25 * radar).astype(np.float32), optical_coverage, sar_coverage


def historical_features(sensors):
    """Batch reproduction of the original NaN gate, zero filling and Region8 averages."""
    sar_gate = np.isnan(sensors[:, :2]).mean(axis=(2, 3)).max(axis=1) <= .50
    vv, vh, green, nir = (np.nan_to_num(sensors[:, i], nan=0, posinf=0, neginf=0) for i in (0, 1, 3, 5))
    denom = green + nir
    ndwi = (green - nir) / np.where(np.abs(denom) < EPS, EPS, denom)
    sar = np.log(np.abs(vv) + EPS) - np.log(np.abs(vh) + EPS)
    ndwi_fill = (~np.isfinite(sensors[:, 3]) | ~np.isfinite(sensors[:, 5])).any(axis=(1, 2))
    sar_fill = (~np.isfinite(sensors[:, 0]) | ~np.isfinite(sensors[:, 1])).any(axis=(1, 2))
    ndwi = regions(np.nan_to_num(ndwi, nan=0, posinf=0, neginf=0)).mean(axis=2).astype(np.float64)
    sar = regions(np.nan_to_num(sar, nan=0, posinf=0, neginf=0)).mean(axis=2).astype(np.float64)
    return (ndwi + .25 * sar).astype(np.float32), sar_gate, ndwi_fill, sar_fill


def fold_roles():
    for index, outer in enumerate(EVENTS):
        calibration = EVENTS[(index + 1) % len(EVENTS)]
        yield outer, {"train": [e for e in EVENTS if e not in (outer, calibration)],
                      "calibration": [calibration], "evaluation": [outer]}


def sample_rows(rows, size, seed):
    """Largest-remainder quotas per event and class, then sample without replacement."""
    rows = rows.sort_values("patch_id")
    if len(rows) <= size:
        return rows.copy().reset_index(drop=True)
    groups = list(rows.groupby(["event_id", "corrected_label"], sort=True))
    exact = np.array([len(group) * size for _, group in groups], dtype=np.int64)
    quota, remainders = np.divmod(exact, len(rows))
    order = np.argsort(-remainders, kind="stable")
    quota[order[:size - quota.sum()]] += 1
    if (quota == 0).any():
        raise ValueError("A nonempty event/class stratum would be lost under the sampling budget")
    rng = np.random.default_rng(seed)
    indices = np.concatenate([rng.choice(group.index.to_numpy(), int(n), replace=False)
                              for (_, group), n in zip(groups, quota)])
    assert len(indices) == size and len(np.unique(indices)) == size
    return rows.loc[rng.permutation(indices)].reset_index(drop=True)


def fit_standardizer(train):
    mean = train.mean(axis=0, dtype=np.float64)
    std = train.std(axis=0, dtype=np.float64)
    return mean, np.where(std < 1e-8, 1., std)


def transform(features, mean, std):
    return ((features - mean) / std).astype(np.float32)
