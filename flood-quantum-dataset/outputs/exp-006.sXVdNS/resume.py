"""Reconstruct the exact post-step-120 RNG using EXP-005's archived draws."""
import random

import numpy as np
import pandas as pd

def reconstructed(seed,source):
    rng=np.random.RandomState(seed)
    angle=rng.uniform(-.05,.05,size=(3,8,3)).astype(np.float32)
    np.testing.assert_array_equal(angle,np.load(source/"initial_theta.npy",allow_pickle=False))
    history=pd.read_csv(source/"history.csv")
    assert history.step.tolist()==list(range(121))
    with np.load(source/"rng_trace.npz",allow_pickle=False) as trace:
        for step in range(120):
            idx=rng.choice(4000,size=256,replace=False)
            delta=rng.choice([-1.,1.],size=(3,8,3)).astype(np.float32)
            np.testing.assert_array_equal(idx,trace["minibatch_indices"][step])
            np.testing.assert_array_equal(delta,trace["perturbation_signs"][step])
    steps=np.arange(1,121)
    np.testing.assert_allclose(history.a_t.iloc[1:],.15/(steps+1)**.602,rtol=1e-14,atol=1e-16)
    np.testing.assert_allclose(history.c_t.iloc[1:],.07/(steps+1)**.101,rtol=1e-14,atol=1e-16)
    final=np.load(source/"final_theta.npy",allow_pickle=False)
    np.testing.assert_array_equal(final,np.load(source/"checkpoints/theta_120.npy",allow_pickle=False))
    return rng.get_state(),random.Random(seed).getstate(),angle,final
