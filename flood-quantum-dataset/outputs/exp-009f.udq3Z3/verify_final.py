"""Verify frozen checkpoints and compare a serial optimizer prefix to a concurrent run."""
import json
from time import perf_counter

import numpy as np
import pandas as pd

from orchestrate import CONFIG, EVENTS, OUT, SEEDS, assign, check_map
import worker as w


def main():
    seal=json.loads((OUT/"evaluation_release.json").read_text())
    check_map(seal["artifacts"],True)
    check_map(json.loads((OUT/"frozen_inputs.json").read_text()),True)
    expected={arm:CFG["updates"] for arm,CFG in CONFIG["quantum"].items()
              if arm in ("legacy","improved")}
    validations=[]
    for seed in SEEDS:
        for event in EVENTS:
            directory=assign(seed,event)
            for arm,end in expected.items():
                w.B.set_seed(seed)
                model=w.model_quantum(arm)
                initial=model.theta.copy()
                initial_path=directory/arm/"initial.npz"
                shadow=np.random.RandomState(0)
                shadow.set_state(np.random.get_state())
                with np.load(initial_path,allow_pickle=False) as ini:
                    np.testing.assert_array_equal(ini["theta"],initial)
                checkpoints={int(p.stem.split("_")[-1]):p for p in (directory/arm).glob("step_*.npz")}
                assert sorted(checkpoints)==sorted(set(range(25,end+1,25))|{120,end})
                for step in range(1,end+1):
                    shadow.choice(4000,256,replace=False)
                    shadow.choice([-1.,1.],initial.shape)
                    if step in checkpoints:
                        history,_,_=w.accelerated.load_checkpoint(checkpoints[step],model)
                        ref=shadow.get_state()
                        state=np.random.get_state()
                        assert ref[0]==state[0] and ref[2:]==state[2:]
                        np.testing.assert_array_equal(ref[1],state[1])
                        assert model.circuit_count==512*step and history[-1]["step"]==step
                assert not np.array_equal(initial,model.theta)
                validations.append(dict(seed=seed,event=event,arm=arm,checkpoint_count=len(checkpoints),
                                        optimizer_statevectors=model.circuit_count))
    pd.DataFrame(validations).to_csv(OUT/"optimizer_verification.csv",index=False)
    directory=assign(0,5)
    training=w.load_role(5,"train")
    serial=[]
    for arm in expected:
        w.B.set_seed(0)
        model=w.model_quantum(arm)
        start=perf_counter()
        for step in range(1,26):
            x,y=w.B.sample_minibatch(training["X"],training["y"],256)
            w.B.spsa_step(model,x,y,a=.15,c=.07,t=step)
        with np.load(directory/arm/"step_0025.npz",allow_pickle=False) as p:
            np.testing.assert_array_equal(model.theta,p["theta"])
            serial.append(dict(seed=0,event=5,arm=arm,steps=25,statevectors=model.circuit_count,
                               max_parameter_delta=0,serial_seconds=perf_counter()-start))
    pd.DataFrame(serial).to_csv(OUT/"serial_parallel_equivalence.csv",index=False)
    print("Verified all checkpoint RNG states and two bit-identical serial/concurrent optimizer prefixes.")


if __name__=="__main__":
    main()
