"""Replay the last seed-7 checkpoint interval without touching run artifacts."""
import json
import random

import numpy as np

from extend import OUT, EXP005, BatchedVQC, base, reference, load_checkpoint, eval_validation

def main():
    root=OUT/"seed_7"
    results={}
    for arm,edges in reference.ARMS.items():
        path=root/arm
        cfg=json.loads((EXP005/f"seed_7/{arm}/configuration.json").read_text())
        data,_=reference.frozen({"dataset_sha256":cfg["benchmark_sha256"]})
        model=BatchedVQC(base.CFG,edges)
        h,_,_=load_checkpoint(path/"checkpoints/step_0975.npz",model)
        for step in range(h[-1]["step"]+1,1001):
            xb,yb=base.sample_minibatch(data["train"]["X"],data["train"]["y"],256)
            base.spsa_step(model,xb,yb,a=.15,c=.07,t=step)
        z,p,_,_=eval_validation(model,data["val"])
        with np.load(path/"checkpoints/step_1000.npz",allow_pickle=False) as f:
            for k,v in (("theta",model.theta),("z",z),("p",p),("rng_keys",np.random.get_state()[1]),
                        ("rng_pos",np.random.get_state()[2]),("python_rng",json.dumps(random.getstate())),
                        ("circuits",model.circuit_count)):
                np.testing.assert_array_equal(f[k],v)
        results[arm]={"seed":7,"restored_step":975,"replayed_to":1000,"exact_match":True,
                      "separate_replay_circuits":25*512+2000}
    reference.write(OUT/"restart_verification.json",results)

if __name__=="__main__":
    main()
