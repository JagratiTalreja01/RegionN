"""Run the fixed benchmark in isolated, single-threaded CPU workers."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import json
from pathlib import Path
import resource
import shutil
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

import worker as w

OUT, E = w.OUT, w.E
CONFIG = json.loads((OUT/"config.json").read_text())
PILOT = (2, 3, 4)
SEEDS = CONFIG["seeds"]
EVENTS = list(map(int, CONFIG["folds"]))
WORKERS = 8


def check_map(mapping, relative=False):
    for path,h in mapping.items():
        assert w.sha(OUT/path if relative else path) == h,path


def assign(seed, event):
    w.SEED = seed
    w.CFG = {**CONFIG, "folds": {str(event): CONFIG["folds"][str(event)]}}
    assert Path(sys.prefix).name=="region_quantum"
    return w.fold_dir(event)


def pilot(event):
    directory = assign(7,event)
    source = E/f"outer-{event:02d}"
    if (directory/"pilot_verification.json").exists():
        return
    assert not directory.exists(), directory
    patterns = ["*manifest.csv", "*.joblib", "thresholds.json", "fit_costs.json",
                "calibration_predictions.csv", "*_fit_observables.npz", "qiskit_equivalence.json"]
    directory.mkdir(parents=True)
    for pattern in patterns:
        for file in source.glob(pattern):
            shutil.copyfile(file,directory/file.name)
    for arm in ("legacy","improved"):
        shutil.copytree(source/arm,directory/arm)
    base = json.loads((E/"evaluation_release.json").read_text())
    for path,h in base["frozen"].items():
        p=Path(path)
        if p.parts[0] == source.name:
            assert w.sha(directory/Path(*p.parts[1:])) == h,path
    for role in ("train","calibration","evaluation"):
        assert w.sha(directory/f"{role}_manifest.csv")==w.sha(w.source_dir(event)/role/"sample_manifest.csv")
    final = []
    for arm in ("legacy","improved"):
        w.B.set_seed(7)
        model = w.model_quantum(arm)
        initial = model.theta.copy()
        shadow = np.random.RandomState(0)
        shadow.set_state(np.random.get_state())
        stages = sorted((directory/arm).glob("step_*.npz"))
        index = {int(f.stem.split("_")[-1]):f for f in stages}
        with np.load(directory/arm/"initial.npz",allow_pickle=False) as f:
            np.testing.assert_array_equal(f["theta"],initial)
        for step in range(1,CONFIG["quantum"][arm]["updates"]+1):
            shadow.choice(4000,256,replace=False)
            shadow.choice([-1.,1.],initial.shape)
            if step in index:
                history,_,_=w.accelerated.load_checkpoint(index[step],model)
                s=shadow.get_state()
                r=np.random.get_state()
                assert s[0]==r[0] and s[2:]==r[2:]
                np.testing.assert_array_equal(s[1],r[1])
                assert model.circuit_count==step*512 and history[-1]["step"]==step
        final.append({"arm":arm,"verified_checkpoint_count":len(stages),"final_statevectors":model.circuit_count})
    # Explicit replay of already released pilot evaluation. Does not release any new fold.
    w.release(pilot_check=True)
    cols = ["probability","rank_score","cutoff","predicted","fixed","native"]
    first=pd.read_csv(directory/"evaluation_predictions.csv",float_precision="round_trip")
    reference=pd.read_csv(source/"evaluation_predictions.csv",float_precision="round_trip")
    keys=["patch_id","scene_id","event_id","order","model","y"]
    pd.testing.assert_frame_equal(first[keys],reference[keys])
    np.testing.assert_allclose(first[cols],reference[cols],rtol=0,atol=2e-12,equal_nan=True)
    w.write(directory/"pilot_verification.json",{"checkpoint_verification":final,"prediction_replay":True,
            "archived_prediction_sha256":w.sha(source/"evaluation_predictions.csv"),
            "pilot_replay_statevectors":12000,
            "max_difference":float(np.nanmax(np.abs(first[cols].to_numpy()-reference[cols].to_numpy())))})
    for name in ("evaluation_predictions.csv","evaluation_costs.json","untrained_evaluation_observables.npy",
                 "improved_evaluation_observables.npy"):
        shutil.copyfile(source/name,directory/name)


def job(task):
    stage, seed, event = task
    directory = assign(seed,event)
    logs = OUT/"logs"
    logs.mkdir(exist_ok=True)
    path = logs/f"{stage}-{seed}-{event:02d}.log"
    with path.open("a",buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        start=perf_counter()
        assert all(p["num_threads"]==1 for p in threadpool_info())
        if stage=="pilot":
            pilot(event)
        elif stage=="fit":
            w.freeze()
        else:
            assert (OUT/"evaluation_release.json").exists()
            w.release()
        stat = {"stage":stage,"seed":seed,"event":event,"wall_seconds":perf_counter()-start,
                "worker_peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
        print(json.dumps(stat),flush=True)
        return stat


def run(tasks, report):
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for stat in pool.map(job,tasks):
            report.append(stat)
            print(json.dumps(stat),flush=True)


def paths_for_seal():
    patterns=("thresholds.json","calibration_predictions.csv","*.joblib","*_fit_observables.npz",
              "*/initial.npz","*/step_*.npz","*manifest.csv")
    paths=set()
    for seed in SEEDS:
        for event in EVENTS:
            d=assign(seed,event)
            assert (d/"thresholds.json").exists()
            for pattern in patterns:
                paths.update(d.glob(pattern))
    return sorted(paths)


def main():
    assert w.sha(OUT/"config.json") == (OUT/"config.sha256").read_text().split()[0]
    check_map(json.loads((OUT/"frozen_inputs.json").read_text()),True)
    check_map(json.loads((OUT/"upstream_sha256.json").read_text()))
    sources=[OUT/"setup.py",OUT/"worker.py",OUT/"orchestrate.py",OUT/"run.sh",
             w.E8/"seed_7/scale_0.25/history.csv"]
    signed={str(p):w.sha(p) for p in sources}
    target=OUT/"execution_source_sha256.json"
    if target.exists():
        assert json.loads(target.read_text())==signed
    else:
        w.write(target,signed)
    report=[]
    run([("pilot",7,e) for e in PILOT],report)
    run([("fit",7,e) for e in EVENTS if e not in PILOT],report)
    run([("fit",s,e) for s in SEEDS[1:] for e in EVENTS],report)
    check_map(json.loads((OUT/"frozen_inputs.json").read_text()),True)
    seal=OUT/"evaluation_release.json"
    if not seal.exists():
        w.write(seal,{"config":w.sha(OUT/"config.json"),
                      "artifacts":{str(p.relative_to(OUT)):w.sha(p) for p in paths_for_seal()}})
    frozen=json.loads(seal.read_text())
    assert frozen["config"]==w.sha(OUT/"config.json")
    check_map(frozen["artifacts"],True)
    print("All 540 thresholds sealed. Releasing new evaluation predictions.",flush=True)
    run([("evaluate",7,e) for e in EVENTS if e not in PILOT],report)
    run([("evaluate",s,e) for s in SEEDS[1:] for e in EVENTS],report)
    pd.DataFrame(report).to_csv(OUT/"worker_resources.csv",index=False)


if __name__=="__main__":
    main()
