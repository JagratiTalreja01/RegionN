"""Batched CPU simulator for the unchanged 8-qubit Region8 gate sequence."""
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
EXP005 = OUT.parent / "exp-005.wswvx9"
sys.path.insert(0, str(EXP005))
import run_seed as reference

base = reference.base
Z = np.array([1 - 2*i.bit_count()/8 for i in range(256)], dtype=np.float64)

def gate_product(a, b, c):
    ca, sa = np.cos(a/2), np.sin(a/2)
    cb, sb = np.cos(b/2), np.sin(b/2)
    e = np.exp(.5j*c)
    return np.array([[e.conjugate()*(cb*ca+1j*sb*sa), e.conjugate()*(-sb*ca-1j*cb*sa)],
                     [e*(sb*ca-1j*cb*sa), e*(cb*ca-1j*sb*sa)]])

class BatchedVQC(base.VQCModel):
    def __init__(self, cfg, edges):
        super().__init__(cfg)
        self.index = np.arange(256)
        for a,b in edges:
            self.index ^= ((self.index>>a)&1)<<b
        self.permutation=np.argsort(self.index)
        self.cached_x = None
        self.circuit_count = 0

    def encode(self, x):
        if x is self.cached_x:
            return self.cached_state
        x=(self.cfg.input_scale*x).astype(np.float32).astype(np.float64)
        state=np.ones((len(x),1),np.complex128)
        for q in range(8):
            angle=x[:,q,None]
            phase=np.exp(.25j*angle)
            state=np.concatenate((state*(np.cos(angle/2)*phase.conjugate()),
                                  state*(np.sin(angle/2)*phase)),axis=1)
        return state

    def states(self,x):
        if x is self.cached_x:
            s=self.cached_state
        else:
            s=self.encode(x)
            self.cached_x,self.cached_state=x,s
        for layer in self.theta.astype(np.float64):
            for q,(a,b,c) in enumerate(layer):
                stride=1<<q
                s=np.einsum("ij,nbjk->nbik",gate_product(a,b,c),s.reshape(len(x),-1,2,stride)).reshape(len(x),256)
            s=s[:,self.permutation].copy(order="C")
        self.circuit_count+=len(x)
        return s

    def forward_batch(self,x):
        s=self.states(x)
        return (s.real**2+s.imag**2) @ Z

    def predict_proba(self,x,batch=256):
        if len(x)<=batch:
            raw=self.forward_batch(x)
        else:
            raw=np.concatenate([self.forward_batch(x[i:i+batch]) for i in range(0,len(x),batch)])
        return base.sigmoid(self.cfg.logit_scale*raw.astype(np.float32)+self.cfg.logit_bias)
