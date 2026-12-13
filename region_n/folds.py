"""Event-disjoint construction and exact identity checks."""
from itertools import combinations

from .preprocessing import CAPS, SEED, fold_roles, sample_rows


def check_disjoint(splits):
    """Check patch, scene and event identities within one outer fold."""
    for name, frame in splits.items():
        if frame.patch_id.duplicated().any():
            raise ValueError(f"Duplicate patch IDs in {name}")
        if frame[["patch_id", "scene_id", "event_id"]].isna().any().any():
            raise ValueError(f"Missing identities in {name}")
    for (lhs, left), (rhs, right) in combinations(splits.items(), 2):
        for key in ("patch_id", "scene_id", "event_id"):
            if set(left[key]) & set(right[key]):
                raise ValueError(f"{key} overlap between {lhs} and {rhs}")


def make_folds(catalog, caps=None, seed=SEED):
    """Build folds from a corrected, sensor-eligible input catalog."""
    if catalog.patch_id.duplicated().any() or not catalog.corrected_label.isin([0, 1]).all():
        raise ValueError("Require unique patches and corrected binary labels")
    limits = CAPS if caps is None else caps
    source = catalog.reset_index(drop=True)
    for event, roles in fold_roles():
        parts = {
            name: sample_rows(source[source.event_id.isin(events)], limits[name], seed)
            for name, events in roles.items()
        }
        if any(part.empty for part in parts.values()):
            raise ValueError(f"Empty role for event {event}")
        check_disjoint(parts)
        yield event, parts
