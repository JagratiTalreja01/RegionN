"""Verify provenance checksums without opening holdout rasters."""
import hashlib
import json
from pathlib import Path
import subprocess

OUT = Path(__file__).resolve().parent
PRIOR = Path("outputs/exp-009c.q14yUz")
OLDER = Path("outputs/exp-009b.AvzP6l")


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify():
    assert subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() == "region-n-revision"
    hashes = {}
    for directory in (PRIOR, OLDER):
        for line in (directory / "SHA256SUMS").read_text().splitlines():
            digest, rel = line.split(maxsplit=1)
            path = directory / rel
            assert sha(path) == digest, path
            hashes[str(path)] = digest
    for rel, digest in json.loads((PRIOR / "input_sha256.json").read_text()).items():
        path = Path(rel)
        if any("bolivia" in piece.lower() for piece in path.parts):
            continue
        assert sha(path) == digest, path
        hashes[rel] = digest
    exp002 = Path("outputs/exp-002.q90xZx/benchmark")
    older_hashes = json.loads((OLDER / "dataset_sha256.json").read_text())
    for rel, digest in older_hashes.items():
        # Previously frozen arrays and archived processed tables are hashed as opaque bytes only.
        if Path(rel).parent == exp002 or rel.startswith("data/processed/"):
            assert sha(Path(rel)) == digest, rel
            hashes[rel] = digest
    (OUT / "verified_input_sha256.json").write_text(json.dumps(hashes, indent=2))
    print(f"Verified {len(hashes):,} upstream files; no source holdout rasters opened.")


if __name__ == "__main__":
    verify()
