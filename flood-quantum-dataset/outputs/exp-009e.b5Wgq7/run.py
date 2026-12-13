"""Prespecified grouped pilot with separate fit/freeze and evaluation stages."""
from dataclasses import replace
import hashlib
from importlib import metadata, util
import json
from pathlib import Path
import random
import resource
import subprocess
import sys
from time import perf_counter
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

OUT = Path(__file__).resolve().parent
D = OUT.parent / "exp-009d.Plp2nj"
E6 = OUT.parent / "exp-006.sXVdNS"
E8 = OUT.parent / "exp-008.u9tSWK"
A9 = OUT.parent / "exp-009a.5RME12"
sys.path.insert(0, str(E6))
import extend as accelerated

B = accelerated.base
CFG = json.loads((OUT / "config.json").read_text())
SEED = CFG["seed"]
EDGES = accelerated.reference.ARMS["aligned"]
MODELS = [f"C{i}" for i in range(1, 7)] + [f"Q{i}" for i in range(6)]
HEADS = {"Q2": slice(0, 1), "Q3": slice(1, 9), "Q4": slice(1, 19), "Q5": slice(1, 19)}
spec = util.spec_from_file_location("archived_readout", A9 / "run.py")
readout = util.module_from_spec(spec)
spec.loader.exec_module(readout)


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def write(path, data):
    accelerated.atomic_json(path, data)


def publish_csv(path, table):
    accelerated.publish(path, lambda tmp: table.to_csv(tmp, index=False, float_format="%.17g"))


def source_files():
    return [OUT / "run.py", OUT / "run.sh", OUT / "config.json", E6 / "engine.py", E6 / "extend.py",
            E6 / "resume.py", E6 / "analyze.py", A9 / "run.py", E8 / "train.py", E8 / "seed_7/scale_0.25/history.csv",
            OUT.parent / "exp-005.wswvx9/run_seed.py", OUT.parent / "exp-003.k55kNj/run_vqc.py",
            Path("src/models/vqc_region8_sim.py")]


def signs(y, p, threshold):
    return (p >= threshold).astype(np.int8)


def fold_dir(fold):
    return OUT / f"outer-{fold:02d}"


def source_dir(fold):
    return D / "folds" / f"outer-{fold:02d}"


def load_role(fold, role):
    directory = source_dir(fold) / role
    manifest = pd.read_csv(directory / "sample_manifest.csv")
    x = np.load(directory / "X.npy", allow_pickle=False)
    y = np.load(directory / "y.npy", allow_pickle=False)
    n = CFG["role_sizes"][role]
    assert x.shape == (n, 8) and x.dtype == np.float32 and np.isfinite(x).all()
    np.testing.assert_array_equal(manifest.order, np.arange(n))
    np.testing.assert_array_equal(y, manifest.corrected_label)
    assert set(y) == {0, 1}
    return {"X": x, "y": y, "manifest": manifest}


def verify():
    assert Path(sys.prefix).name == "region_quantum"
    assert subprocess.check_output(["git", "branch", "--show-current"], text=True).strip() == "region-n-revision"
    assert sha(OUT / "config.json") == (OUT / "config.sha256").read_text().split()[0]
    inputs = {}
    for line in (D / "SHA256SUMS").read_text().splitlines():
        expected, rel = line.split(maxsplit=1)
        actual = sha(D / rel)
        assert actual == expected, rel
        inputs[str(D / rel)] = actual
    for directory, names in [(E6, ["engine.py", "extend.py", "resume.py", "analyze.py"]),
                             (A9, ["run.py"]), (E8, ["train.py"])]:
        archived = {Path(path).name: digest for digest, path in
                    (line.split(maxsplit=1) for line in (directory / "artifact_sha256.txt").read_text().splitlines())
                    if Path(path).parent.name == directory.name}
        for name in names:
            assert sha(directory / name) == archived[name], name
    source_hashes = {str(p): sha(p) for p in source_files()}
    assert sha(E8 / "seed_7/scale_0.25/history.csv") == "72dd2548feeed429a2503aa226d1865594d0671d77bb1cf87ed2438c6935099b"
    assert EDGES == [tuple(a) for a in CFG["quantum"]["observable_edges"]]
    policy = json.loads((D / "preprocessing_config.json").read_text())
    assert policy["primary_policy"] == "P2" and policy["minimum_region_pair_coverage"] == .5
    assert policy["annotation"] == {"minimum_valid_fraction": .90,
                                    "positive_water_fraction_gte": .10, "negative_water_fraction_lte": .01}
    data = pd.read_parquet(D / "dataset-v1/manifest.parquet").set_index("patch_id")
    raw = pd.read_parquet(D / "dataset-v1/eligible_region8_raw.parquet").set_index("patch_id")
    assert data.index.is_unique and raw.index.is_unique
    checks = {}
    for key, (cal, _) in CFG["folds"].items():
        fold = int(key)
        roles = {r: pd.read_csv(source_dir(fold) / r / "sample_manifest.csv")
                 for r in CFG["role_sizes"]}
        for c in ("patch_id", "scene_id", "event_id", "geography", "catalog_s1_datetime"):
            ids = [set(d[c]) for d in roles.values()]
            assert sum(map(len, ids)) == len(set.union(*ids)), c
        assert set(roles["evaluation"].event_id) == {fold} and set(roles["calibration"].event_id) == {cal}
        for manifest in roles.values():
            rows = data.loc[manifest.patch_id]
            assert rows.included.all() and rows.annotation_eligible.all()
            assert (rows.valid_annotation_fraction >= .90).all() and (rows.minimum_regional_coverage >= .50).all()
            label = rows.corrected_label.astype(int)
            assert (rows.water_fraction[label == 1] >= .10).all() and (rows.water_fraction[label == 0] <= .01).all()
            np.testing.assert_array_equal(label, manifest.corrected_label)
        tr = roles["train"]
        xraw = np.stack(raw.loc[tr.patch_id, "region8_raw"]).astype(np.float64)
        stats = json.loads((source_dir(fold) / "preprocessing_stats.json").read_text())["standardization"]
        assert stats["fit_role"] == "train"
        assert stats["training_sample_manifest_sha256"] == sha(source_dir(fold) / "train/sample_manifest.csv")
        np.testing.assert_array_equal(xraw.mean(axis=0), stats["mean"])
        np.testing.assert_array_equal(np.where(xraw.std(axis=0) < 1e-8, 1, xraw.std(axis=0)), stats["std"])
        for r in ("train", "calibration"):
            actual = load_role(fold, r)
            reference = np.stack(raw.loc[actual["manifest"].patch_id, "region8_raw"])
            np.testing.assert_array_equal(actual["X"], ((reference - stats["mean"]) / stats["std"]).astype(np.float32))
        checks[key] = "roles disjoint, annotation and sensor policies verified, scaler reproduced from training, evaluation arrays hash-only pre-release"
    out = OUT / "verification_pre_fit.json"
    evidence = {"inputs": inputs, "sources": source_hashes, "folds": checks,
                "versions": {p: metadata.version(p) for p in ("numpy", "pandas", "scikit-learn", "qiskit", "scipy", "joblib")},
                "python": sys.version, "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()}
    if out.exists():
        assert json.loads(out.read_text()) == evidence
    else:
        write(out, evidence)
    print("Verified three canonical folds and accelerated sources.", flush=True)


def current_inputs():
    evidence = json.loads((OUT / "verification_pre_fit.json").read_text())
    for path, expected in {**evidence["inputs"], **evidence["sources"]}.items():
        assert sha(path) == expected, path


def model_quantum(arm):
    spec = CFG["quantum"][arm]
    return accelerated.BatchedVQC(replace(B.CFG, input_scale=spec["scale"]),
                                  accelerated.reference.ARMS[spec["topology"].split()[0]])


def train_quantum(directory, arm, train, schedule):
    output = directory / arm
    output.mkdir(exist_ok=True)
    B.set_seed(SEED)
    model = model_quantum(arm)
    initial = model.theta.copy()
    ini = output / "initial.npz"
    if not ini.exists():
        accelerated.save_checkpoint(ini, model, [{"step": 0}], [], [], {}, 0., 0.)
    with np.load(ini, allow_pickle=False) as state:
        np.testing.assert_array_equal(initial, state["theta"])
    end = CFG["quantum"][arm]["updates"]
    paths = sorted(output.glob("step_*.npz"))
    history, elapsed, _ = accelerated.load_checkpoint(paths[-1] if paths else ini, model)
    for t in range(history[-1]["step"] + 1, end + 1):
        a_t = .15 / (t+1)**.602 if arm == "legacy" or t <= 120 else (.15 / 122**.602) * (122/(t+1))**.3
        a = .15 if arm == "legacy" or t <= 121 else a_t * (t+1)**.602
        c_t = .07 / (t+1)**.101
        if arm == "improved":
            assert np.isclose(a/(t+1)**.602, schedule.at[t, "a_t"], atol=1e-16, rtol=1e-13)
            assert np.isclose(c_t, schedule.at[t, "c_t"], atol=1e-16, rtol=1e-13)
        start = perf_counter()
        x, y = B.sample_minibatch(train["X"], train["y"], 256)
        loss, grad = B.spsa_step(model, x, y, a=a, c=.07, t=t)
        elapsed += perf_counter() - start
        assert np.isfinite(model.theta).all() and np.isfinite(loss)
        history.append({"step": t, "batch_loss": loss, "gradient_norm": grad, "a_t": a_t, "c_t": c_t})
        if t % 25 == 0 or t in (120, end):
            accelerated.save_checkpoint(output / f"step_{t:04d}.npz", model, history, [], [], {}, elapsed, 0.)
        if t in (120, 500, 1000):
            print(directory.name, arm, t, f"{elapsed:.2f}s", flush=True)
    assert model.circuit_count == 512 * end and not np.array_equal(model.theta, initial)
    if not (output / "history.csv").exists():
        publish_csv(output / "history.csv", pd.DataFrame(history))
    return {"fit_seconds": elapsed, "spsa_updates": end, "optimizer_statevectors": model.circuit_count}


def load_quantum(directory, arm, initial=False):
    output = directory / arm
    model = model_quantum(arm)
    path = output / ("initial.npz" if initial else f"step_{CFG['quantum'][arm]['updates']:04d}.npz")
    with np.load(path, allow_pickle=False) as state:
        model.theta = state["theta"].copy()
    return model


def features_legacy(model, data):
    start = perf_counter()
    mean = np.concatenate([model.forward_batch(data["X"][i:i+256])
                           for i in range(0, len(data["y"]), 256)])
    return mean, perf_counter()-start


def fit_estimator(model, x, y):
    start = perf_counter()
    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        model.fit(x, y)
    elapsed = perf_counter()-start
    last = model[-1] if hasattr(model, "steps") else model
    params = getattr(last, "coef_", np.array([])).size + getattr(last, "intercept_", np.array([])).size if not isinstance(last, SVC) else last.dual_coef_.size + last.intercept_.size + last.probA_.size + last.probB_.size
    count = {"fit_seconds": elapsed, "fitted_parameters": int(params),
             "convergence_warning": any(issubclass(w.category, ConvergenceWarning) for w in found),
             "warnings": [str(w.message) for w in found]}
    if isinstance(last, SVC):
        count.update(support_vectors=int(last.support_.size), effective_gamma=float(last._gamma),
                     kernel_fit_status=int(last.fit_status_), n_iter=last.n_iter_.tolist())
    elif isinstance(last, MLPClassifier):
        count.update(fitted_parameters=sum(a.size for a in last.coefs_ + last.intercepts_),
                     epochs=last.n_iter_, optimizer_updates=last._optimizer.t,
                     samples_seen=last.t_, final_training_loss=float(last.loss_))
        assert count["fitted_parameters"] == 91 and last.n_iter_ == 1000 and last._optimizer.t == 16000
    else:
        count["n_iter"] = last.n_iter_.tolist()
    return count


def candidates():
    options = CFG["classical"]
    for tag, weight in zip(MODELS[:4], [None, "balanced", None, "balanced"]):
        cls, key = (LogisticRegression, "lr") if tag in ("C1", "C2") else (SVC, "svm")
        yield tag, cls(**options[key], class_weight=weight)
    yield "C5", make_pipeline(StandardScaler(), LogisticRegression(**options["lr"]))
    yield "C6", MLPClassifier(**options["mlp"])


def design(tag, x):
    return readout.design(x, True) if tag == "C5" else x


def estimate(model, x):
    start = perf_counter()
    p = model.predict_proba(x)[:, 1]
    if isinstance(model, SVC):
        rank = model.decision_function(x)
        native = model.predict(x)
    else:
        rank = p
        native = None
    return p, rank, native, perf_counter()-start


def predictions(data, results, thresholds):
    export = []
    identifiers = data["manifest"][["patch_id", "scene_id", "event_id", "order"]]
    for tag, (p, rank, native, _) in results.items():
        assert np.isfinite(p).all() and np.isfinite(rank).all() and np.all((p >= 0) & (p <= 1))
        t = thresholds[tag]
        export.append(identifiers.assign(model=tag, y=data["y"], probability=p, rank_score=rank,
                                         cutoff=t, predicted=signs(data["y"], p, t),
                                         fixed=signs(data["y"], p, .5),
                                         native=native if native is not None else np.nan))
    return pd.concat(export, ignore_index=True)


def freeze():
    current_inputs()
    schedule = pd.read_csv(E8 / "seed_7/scale_0.25/history.csv").set_index("step")
    for key in CFG["folds"]:
        fold = int(key)
        directory = fold_dir(fold)
        directory.mkdir(exist_ok=True)
        if (directory / "thresholds.json").exists():
            continue
        for role in ("train", "calibration", "evaluation"):
            path = directory / f"{role}_manifest.csv"
            if not path.exists():
                path.write_bytes((source_dir(fold) / role / "sample_manifest.csv").read_bytes())
        train, cal = [load_role(fold, r) for r in ("train", "calibration")]
        costs, results = {}, {}
        for arm in ("legacy", "improved"):
            costs[arm] = train_quantum(directory, arm, train, schedule)
        for tag, model in candidates():
            costs[tag] = fit_estimator(model, design(tag, train["X"]), train["y"])
            path = directory / f"{tag}.joblib"
            if not path.exists():
                accelerated.publish(path, lambda tmp: joblib.dump(model, tmp))
            model = joblib.load(path)
            results[tag] = estimate(model, design(tag, cal["X"]))
            costs[tag]["calibration_inference_seconds"] = results[tag][-1]
        legacy = load_quantum(directory, "legacy")
        legacy_mean, seconds = features_legacy(legacy, cal)
        p = readout.probs(legacy_mean)
        results["Q0"] = (p, p, None, seconds)
        circuits = {"legacy": {"calibration": legacy.circuit_count, "calibration_seconds": seconds}}
        references = []
        for arm, initial, tags in [("improved", False, ("Q1", "Q2", "Q3", "Q4")),
                                   ("untrained", True, ("Q5",))]:
            model = load_quantum(directory, "improved", initial)
            tr_ob, tr_seconds = readout.extract(model, train)
            references.append(readout.check(SEED, arm, model.theta, train, tr_ob))
            ca_ob, ca_seconds = readout.extract(model, cal)
            circuits[arm] = {"train": len(train["y"]), "calibration": len(cal["y"]),
                             "train_seconds": tr_seconds, "calibration_seconds": ca_seconds,
                             "qiskit_reference": 12}
            assert model.circuit_count == len(train["y"]) + len(cal["y"])
            path = directory / f"{arm}_fit_observables.npz"
            if not path.exists():
                accelerated.atomic_arrays(path, train=tr_ob, calibration=ca_ob)
            for tag in tags:
                if tag == "Q1":
                    p = readout.probs(ca_ob[:, 0])
                    results[tag] = (p, p, None, 0.)
                    continue
                sel = HEADS[tag]
                cls = LogisticRegression(**readout.SETTINGS)
                costs[tag] = fit_estimator(cls, tr_ob[:, sel], train["y"])
                path = directory / f"{tag}.joblib"
                if not path.exists():
                    accelerated.publish(path, lambda tmp: joblib.dump(cls, tmp))
                cls = joblib.load(path)
                results[tag] = estimate(cls, ca_ob[:, sel])
                costs[tag]["calibration_readout_inference_seconds"] = results[tag][-1]
        assert set(results) == set(MODELS)
        cutoffs = {tag: B.threshold_for(cal["y"], results[tag][0]) for tag in MODELS}
        for name, obj in [("fit_costs.json", {"fit": costs, "observables": circuits}),
                          ("qiskit_equivalence.json", references)]:
            if not (directory / name).exists():
                write(directory / name, obj)
        path = directory / "calibration_predictions.csv"
        if not path.exists():
            publish_csv(path, predictions(cal, results, cutoffs))
        write(directory / "thresholds.json", cutoffs)
        print(directory.name, "all thresholds frozen", flush=True)
    seal = OUT / "evaluation_release.json"
    patterns = ("thresholds.json", "calibration_predictions.csv", "*.joblib", "*_fit_observables.npz",
                "*/initial.npz", "*/step_*.npz", "*manifest.csv")
    paths = [path for key in CFG["folds"] for pattern in patterns for path in fold_dir(int(key)).glob(pattern)]
    expected = {"config": sha(OUT / "config.json"), "verification": sha(OUT / "verification_pre_fit.json"),
                "frozen": {str(path.relative_to(OUT)): sha(path) for path in sorted(set(paths))}}
    if seal.exists():
        assert expected == json.loads(seal.read_text())
    else:
        write(seal, expected)


def release():
    seal = json.loads((OUT / "evaluation_release.json").read_text())
    current_inputs()
    assert sha(OUT / "config.json") == seal["config"]
    assert sha(OUT / "verification_pre_fit.json") == seal["verification"]
    for rel, h in seal["frozen"].items():
        assert sha(OUT / rel) == h, rel
    raw = pd.read_parquet(D / "dataset-v1/eligible_region8_raw.parquet").set_index("patch_id")
    for key in CFG["folds"]:
        fold = int(key)
        directory = fold_dir(fold)
        if (directory / "evaluation_costs.json").exists():
            continue
        data = load_role(fold, "evaluation")
        scaler = json.loads((source_dir(fold) / "preprocessing_stats.json").read_text())["standardization"]
        xraw = np.stack(raw.loc[data["manifest"].patch_id, "region8_raw"])
        np.testing.assert_array_equal(data["X"], ((xraw-scaler["mean"])/scaler["std"]).astype(np.float32))
        cutoffs = json.loads((directory / "thresholds.json").read_text())
        results, timings = {}, {}

        for tag in MODELS[:6]:
            start = perf_counter()
            x = design(tag, data["X"])
            results[tag] = estimate(joblib.load(directory / f"{tag}.joblib"), x)
            timings[tag] = {"decision_and_probability_seconds": results[tag][-1]}
            if tag == "C5":
                timings[tag]["design_seconds"] = perf_counter()-start-results[tag][-1]
            again = estimate(joblib.load(directory / f"{tag}.joblib"), x)
            check_predictions(results[tag], again)
        legacy = load_quantum(directory, "legacy")
        z, seconds = features_legacy(legacy, data)
        start = perf_counter()
        p = readout.probs(z)
        output_seconds = perf_counter()-start
        results["Q0"] = (p, p, None, output_seconds)
        again, _ = features_legacy(load_quantum(directory, "legacy"), data)
        np.testing.assert_allclose(z, again, atol=2e-12, rtol=0)
        timings["legacy"] = {"evaluation_statevectors": legacy.circuit_count,
                             "verification_statevectors": len(data["y"]), "extraction_seconds": seconds}
        timings["Q0"] = {"readout_seconds": output_seconds, "end_to_end_seconds": seconds + output_seconds}
        for arm, initial, tags in [("improved", False, ("Q1", "Q2", "Q3", "Q4")), ("untrained", True, ("Q5",))]:
            model = load_quantum(directory, "improved", initial)
            ob, seconds = readout.extract(model, data)
            again, _ = readout.extract(load_quantum(directory, "improved", initial), data)
            np.testing.assert_allclose(ob, again, atol=2e-12, rtol=0)
            path = directory / f"{arm}_evaluation_observables.npy"
            if not path.exists():
                accelerated.publish(path, lambda tmp: np.save(tmp, ob, allow_pickle=False))
            timings[arm] = {"evaluation_statevectors": model.circuit_count, "verification_statevectors": len(data["y"]),
                            "extraction_seconds": seconds}
            for tag in tags:
                if tag == "Q1":
                    start = perf_counter()
                    p = readout.probs(ob[:, 0])
                    results[tag] = (p, p, None, perf_counter()-start)
                else:
                    head = joblib.load(directory / f"{tag}.joblib")
                    results[tag] = estimate(head, ob[:, HEADS[tag]])
                    check_predictions(results[tag], estimate(joblib.load(directory / f"{tag}.joblib"), again[:, HEADS[tag]]))
                timings[tag] = {"readout_seconds": results[tag][-1], "end_to_end_seconds": seconds + results[tag][-1]}
        path = directory / "evaluation_predictions.csv"
        if not path.exists():
            publish_csv(path, predictions(data, results, cutoffs))
        write(directory / "evaluation_costs.json", timings)
        print(directory.name, "held-out predictions saved; repeated inference verified", flush=True)
    write(OUT / "evaluation_verification.json", {"source_hashes_verified": True, "evaluation_after_release": True,
          "saved_checkpoint_reload_and_repeat": "all estimators and states; 2e-12 absolute tolerance",
          "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def check_predictions(first, second):
    for a, b in zip(first[:3], second[:3]):
        if a is not None:
            np.testing.assert_allclose(a, b, atol=2e-12, rtol=0)


if __name__ == "__main__":
    {"verify": verify, "fit": freeze, "evaluate": release}[sys.argv[1]]()
