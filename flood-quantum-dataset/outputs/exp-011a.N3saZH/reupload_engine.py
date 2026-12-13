"""Region8 exact accelerated CPU circuit with explicit re-encoding positions."""
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from qiskit import QuantumCircuit

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"exp-010a.MJeCoc"))
import joint as shared

base=shared.base
B=shared.B
reference=base.accelerated.reference
batched=base.accelerated.BatchedVQC
gate_product=sys.modules[batched.__module__].gate_product
EDGES=base.EDGES


def scale(tag, positions):
    return .25/len(positions) if tag in ("R3","R4") else .25


class Reupload(batched):
    def __init__(self, positions, strength):
        super().__init__(replace(B.CFG,input_scale=strength),EDGES)
        self.positions=tuple(positions)
        assert self.positions == tuple(sorted(set(self.positions))) and self.positions[0]==1
        assert all(1<=p<=3 for p in self.positions)
        self.encoded_matrices=None

    def states(self,x):
        if self.cached_x is x:
            s=self.cached_state
        else:
            s=self.encode(x)
            self.cached_x,self.cached_state=x,s
            if len(self.positions)>1:
                angle=(self.cfg.input_scale*x).astype(np.float32).astype(np.float64)
                matrices=[]
                for q in range(8):
                    a=angle[:,q]
                    matrices.append(np.moveaxis(gate_product(np.zeros_like(a),a,.5*a),-1,0))
                self.encoded_matrices=matrices
        for i,layer in enumerate(self.theta.astype(np.float64),1):
            if i != 1 and i in self.positions:
                for q,matrix in enumerate(self.encoded_matrices):
                    stride=1<<q
                    s=np.einsum("nij,najk->naik",matrix,s.reshape(len(x),-1,2,stride)).reshape(len(x),256)
            for q,(a,b,c) in enumerate(layer):
                stride=1<<q
                s=np.einsum("ij,nbjk->nbik",gate_product(a,b,c),s.reshape(len(x),-1,2,stride)).reshape(len(x),256)
            s=s[:,self.permutation].copy(order="C")
        self.circuit_count+=len(x)
        return s


def qiskit_circuit(x,theta,positions,strength):
    """Independent gate-level construction, with the original float32 angle conversion."""
    circuit=QuantumCircuit(8)
    angles=(strength*x).astype(np.float32)
    for i,layer in enumerate(theta,1):
        if i in positions:
            for q,angle in enumerate(angles):
                circuit.ry(float(angle),q)
                circuit.rz(.5*float(angle),q)
        for q,angles_q in enumerate(layer):
            circuit.rx(float(angles_q[0]),q)
            circuit.ry(float(angles_q[1]),q)
            circuit.rz(float(angles_q[2]),q)
        for control,target in EDGES:
            circuit.cx(control,target)
    return circuit
