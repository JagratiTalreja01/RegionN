import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from qiskit import QuantumCircuit

import numpy as np
import pandas as pd

from region_n.circuits import GRIDS, circuit, observables, readout, resource_counts, spsa_step, topology
from region_n.classical import estimator, trig_features
from region_n.folds import check_disjoint, make_folds
from region_n.labels import classify_patch
from region_n.measurement import correct_parities, depolarizing, sampled_observables
from region_n.offline import compile_snapshot
from region_n.pooling import cells, eligibility, extract, proxies
from region_n.preprocessing import EVENTS, Grid, align_sensor
from region_n.separable import coefficients, individual_z


class TestRegionN(unittest.TestCase):
    def test_row_major_and_gate_counts(self):
        source = np.arange(1024).reshape(1, 32, 32)
        self.assertEqual(cells(source, 4, 2)[0, :, 0].tolist(), [0, 16, 256, 272, 512, 528, 768, 784])
        self.assertEqual(topology(8, "aligned")[:4], [(0, 1), (2, 3), (4, 5), (6, 7)])
        self.assertIn((1, 2), topology(8, "legacy"))
        self.assertNotIn((1, 2), topology(8, "aligned"))
        for n, gates in zip(GRIDS, [118, 248, 508, 1040, 2104, 4256]):
            counts = resource_counts(n)
            qc = circuit(np.zeros(n), np.zeros((3, n, 3)))
            self.assertEqual(qc.size(), gates)
            self.assertEqual(counts["angles"], 9*n)
            self.assertEqual(counts["cnot"], qc.count_ops()["cx"])

    def test_labels(self):
        self.assertEqual(classify_patch(np.full((32, 32), -1)).status, "all_nodata")
        patch = np.zeros((32, 32), dtype=np.int16)
        patch.flat[:80] = -1
        patch.flat[80:180] = 1
        result = classify_patch(patch)
        self.assertEqual(result.valid, 944)
        self.assertEqual(result.label, 1)
        with self.assertRaises(ValueError):
            classify_patch(np.full((32, 32), 255, dtype=np.uint8))

    def test_masks(self):
        s = np.zeros((1, 6, 32, 32))
        s[:, 3:6] = 1
        v = np.ones_like(s, dtype=bool)
        counts, means, _ = extract(proxies(s, v), 4, 2)
        self.assertTrue(eligibility(counts, means)[0])
        self.assertEqual(counts[0, 1, 0], 128)
        v[:, 1, :8, :16] = False
        counts, means, _ = extract(proxies(s, v), 4, 2)
        self.assertFalse(eligibility(counts, means)[0])
        grid = Grid((2, 2), None, None)
        values, valid = align_sensor(np.zeros((2, 2)), np.eye(2, dtype=bool), grid, grid)
        self.assertEqual(values[0, 0], 0)
        self.assertTrue(np.isnan(values[0, 1]))
        self.assertFalse(valid[0, 1])

    def test_fold_roles_and_leakage(self):
        data = pd.DataFrame([{"patch_id": f"{e}-{y}", "scene_id": f"s{e}", "event_id": e,
                              "corrected_label": y} for e in EVENTS for y in (0, 1)])
        folds = list(make_folds(data))
        self.assertEqual(len(folds), 9)
        _, parts = folds[0]
        check_disjoint(parts)
        for key in ("patch_id", "scene_id", "event_id"):
            contaminated = parts["evaluation"].copy()
            contaminated.iloc[0, contaminated.columns.get_loc(key)] = parts["train"].iloc[0][key]
            with self.assertRaises(ValueError):
                check_disjoint(dict(parts, evaluation=contaminated))

    def test_exact_separable_and_trig(self):
        rng = np.random.default_rng(11)
        x = rng.normal(size=8).astype(np.float32)
        t = rng.normal(size=(3, 8, 3)).astype(np.float32)
        qc = circuit(x, t, kind="separable")
        z, zz = observables(qc)
        expected = individual_z(x[None, :], coefficients(t))[0]
        np.testing.assert_allclose(z, expected, atol=1e-12)
        np.testing.assert_allclose(zz, [z[i]*z[j] for i,j in topology(8,"aligned")], atol=1e-12)
        np.testing.assert_allclose(observables(qc, method="mps", max_bond=4)[0], z, atol=1e-12)
        self.assertEqual(trig_features(x[None,:], topology(8,"aligned")).shape, (1,114))
        self.assertEqual(readout(x,z,zz,head="h8").shape, (26,))

    def test_local_shots_noise_and_correction(self):
        qc = circuit(np.zeros(8), np.zeros((3, 8, 3)))
        np.testing.assert_array_equal(sampled_observables(qc, 16, 0), np.ones(18))
        self.assertTrue(np.isfinite(sampled_observables(qc, 16, 0, noise=depolarizing(.005,.01))).all())
        np.testing.assert_array_equal(correct_parities(np.ones(18),np.zeros(8),np.zeros(8),
                                                       topology(8,"aligned")), np.ones(18))
        self.assertEqual(circuit(np.zeros(8), np.zeros((3,8,3)), uploads=(1,2,3)).size(), 150)
        self.assertEqual(estimator("mlp").hidden_layer_sizes, (9,))

    def test_offline_target_compilation(self):
        support = {"qargs": [0], "no_properties": True}
        snapshot = {
            "qubits": 1, "dt_s": None, "timing": {},
            "qubit_properties": [{"t1_s": None, "t2_s": None, "frequency_hz": None}],
            "instructions": {name: {"num_qubits": 1, "properties": [support]}
                             for name in ("rz", "sx", "measure")},
        }
        qc = QuantumCircuit(1, 1)
        qc.h(0)
        qc.measure(0, 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.json"
            path.write_text(json.dumps(snapshot))
            result, skipped = compile_snapshot(qc, path)
        self.assertFalse(skipped)
        self.assertTrue(set(result.count_ops()) <= {"rz", "sx", "measure"})

    def test_spsa(self):
        t = np.ones((3, 8, 3), dtype=np.float32)
        obj = lambda x: float(np.square(x).sum())
        a = spsa_step(t, obj, np.random.default_rng(2), 121, slow=True)
        b = spsa_step(t, obj, np.random.default_rng(2), 121)
        np.testing.assert_array_equal(a, b)
        self.assertLess(obj(a), obj(t))

    def test_frozen_result_tables(self):
        files = Path(__file__).resolve().parents[1] / "results" / "aggregate"
        expected = json.loads((files/"sha256.json").read_text())
        self.assertEqual(set(expected), {p.name for p in files.glob("*.tex")})
        for name, digest in expected.items():
            self.assertEqual(hashlib.sha256((files/name).read_bytes()).hexdigest(), digest)
        table = (files/"principal_predictive_results.tex").read_text()
        self.assertIn("C6 & 0.95004", table)
        self.assertIn("std-H8 & 0.93385", table)


if __name__ == "__main__":
    unittest.main()
