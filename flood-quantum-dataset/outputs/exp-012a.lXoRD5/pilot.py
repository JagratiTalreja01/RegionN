"""Controlled CNOT pilot on the immutable EXP-009F folds."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout,redirect_stderr
import json
from pathlib import Path
import resource
import subprocess
import sys
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from threadpoolctl import threadpool_info

OUT=Path(__file__).resolve().parent
F=OUT.parent/"exp-009f.udq3Z3"
sys.path.insert(0,str(OUT.parent/"exp-011b.R43rDZ"))
import benchmark as b
e=b.e
B=e.B
cfg=json.loads((OUT/"config.json").read_text())
EV={int(k):v for k,v in cfg["folds"].items()}
EDGES={k:[tuple(x) for x in v] for k,v in cfg["edges"].items() if isinstance(v,list)}
PERM=cfg["permutation"]
EDGES["E2"]=[(PERM[i],PERM[j]) for i,j in EDGES["E0"]]
TAGS=["E0","E1","E2","E3","E4"]
L,R=np.asarray(EDGES["E0"]).T
sha=b.sha
write=b.write
load=e.shared.load
NPZ=e.npz
ARCH=e.base.accelerated
gate=sys.modules[ARCH.BatchedVQC.__module__].gate_product


def model(tag):
    from dataclasses import replace
    return ARCH.BatchedVQC(replace(B.CFG,input_scale=.25),EDGES[tag])


def dest(fold,tag):
    return OUT/f"outer-{fold:02d}"/tag


def circuit(tag,x,theta):
    qc=QuantumCircuit(8)
    for q,v in enumerate((.25*x).astype(np.float32)):
        qc.ry(float(v),q)
        qc.rz(float(v)/2,q)
    for layer in theta:
        for q,(a,c,d) in enumerate(layer):
            qc.rx(float(a),q)
            qc.ry(float(c),q)
            qc.rz(float(d),q)
        for i,j in EDGES[tag]:
            qc.cx(i,j)
    return qc


def product(x,theta):
    """Eight independent two-amplitude trajectories, in qubit index order."""
    a=(.25*x).astype(np.float32).astype(float)
    phase=np.exp(.25j*a)
    psi=np.stack([np.cos(a/2)*phase.conj(),np.sin(a/2)*phase],axis=-1)
    for layer in theta.astype(float):
        for q,(a,c,d) in enumerate(layer):
            psi[:,q,:]=psi[:,q,:]@gate(a,c,d).T
    return psi


def tensor(psi):
    result=np.ones((len(psi),1),complex)
    for q in range(8):
        result=np.concatenate((result*psi[:,q,0,None],result*psi[:,q,1,None]),axis=1)
    return result


def product_obs(x,theta):
    psi=product(x,theta)
    z=abs(psi[:,:,0])**2-abs(psi[:,:,1])**2
    return np.column_stack([z.mean(1),z,z[:,L]*z[:,R]])


def density(state,keep):
    bits=[7-i for i in reversed(keep)]
    rest=[i for i in range(8) if i not in bits]
    wave=state.reshape(-1,*([2]*8)).transpose([0,*[i+1 for i in bits+rest]])
    wave=wave.reshape(len(state),2**len(keep),-1)
    dm=wave@wave.conj().transpose(0,2,1)
    np.testing.assert_allclose(dm,dm.conj().transpose(0,2,1),atol=1e-12,rtol=0)
    np.testing.assert_allclose(dm.trace(axis1=1,axis2=2),1.,atol=1e-12,rtol=0)
    assert np.linalg.eigvalsh(dm).min()>=-1e-12
    return dm


def entropy(dm):
    eig=np.linalg.eigvalsh(dm)
    p=np.where(eig>1e-12,eig,0.)
    return -np.sum(p*np.log2(np.where(p>0,p,1.)),axis=1)


def components(tag):
    pending=set(range(8)); result=[]
    while pending:
        group={min(pending)}
        for _ in range(8):
            for i,j in EDGES[tag]:
                if i in group or j in group:
                    group.update((i,j))
        result.append(sorted(group)); pending-=group
    return result


def kernel(fold,tag):
    train=load(fold,"train")
    B.set_seed(7); m=model(tag)
    for i in range(1,7):
        e.update(m,train,i)
    return m.theta.copy(),np.random.get_state()


def verify():
    assert Path(sys.prefix).name=="region_quantum"
    assert subprocess.check_output(["git","branch","--show-current"],text=True).strip()=="region-n-revision"
    assert sha(OUT/"config.json")== (OUT/"config.sha256").read_text().split()[0]
    checked={}
    for root in (F,F.parent/"exp-009d.Plp2nj",F.parent/"exp-011b.R43rDZ"):
        b.checked_inventory(root,checked)
    for rel,h in json.loads((F/"upstream_sha256.json").read_text()).items():
        assert sha(rel)==h,rel
        checked[rel]=h
    for path in (OUT/"config.json",OUT/"pilot.py",OUT/"run.sh"):
        checked[str(path)]=sha(path)
    assert sorted(PERM)==list(range(8))
    assert [(PERM.index(i),PERM.index(j)) for i,j in EDGES["E2"]]==EDGES["E0"]
    assert EDGES["E3"]+EDGES["E4"]==EDGES["E0"]
    train=load(2,"train")
    rng=np.random.default_rng(1204)
    x=np.vstack([np.zeros((1,8),np.float32),rng.normal(size=(4,8)).astype(np.float32),train["X"][:8]])
    theta=rng.normal(0,.6,size=(3,8,3)).astype(np.float32)
    checks=[]
    accelerated=0
    for tag in TAGS:
        m=model(tag);m.theta=theta.copy()
        states=m.states(x)
        accelerated+=m.circuit_count
        ex=oe=0.
        for row,state in zip(x,states):
            qc=circuit(tag,row,theta)
            q=Statevector.from_instruction(qc)
            phase=np.vdot(q.data,state)
            ex=max(ex,float(np.abs(q.data*phase/abs(phase)-state).max()))
            z=[q.expectation_value(e.readout.pauli(i)).real for i in range(8)]
            zz=[q.expectation_value(e.readout.pauli(i,j)).real for i,j in EDGES["E0"]]
            oe=max(oe,float(np.max(np.abs(np.r_[np.mean(z),z,zz]-(abs(state)**2)@e.SIGN))))
        assert max(ex,oe)<2e-12
        qc=circuit(tag,x[0],theta)
        assert qc.size()==88+3*len(EDGES[tag]) and qc.count_ops().get("cx",0)==3*len(EDGES[tag])
        factor=0.
        if len(components(tag))>1:
            factor=max(float(entropy(density(states,g)).max()) for g in components(tag))
            assert factor<2e-12
        result=dict(architecture=tag,gates=qc.size(),cnot=3*len(EDGES[tag]),depth=qc.depth(),qubits=8,
                    encoding_gates=16,rotations=72,angles=72,basis=1,components="/".join(map(str,map(len,components(tag)))),
                    geographical_edges=sum(tuple(sorted(pair)) in EDGES["E0"] for pair in EDGES[tag]),
                    state_error=ex,observable_error=oe,component_entropy=factor)
        if tag=="E1":
            actual=(abs(states)**2)@e.SIGN
            np.testing.assert_allclose(tensor(product(x,theta)),states,rtol=0,atol=2e-12)
            np.testing.assert_allclose(product_obs(x,theta),actual,rtol=0,atol=2e-12)
            np.testing.assert_allclose(e.readout.probs(product_obs(x,theta)[:,0]),e.readout.probs(actual[:,0]),rtol=0,atol=2e-12)
            result["max_connected"]=float(np.max(abs(features(actual,"M6")[:,8:])))
            result["max_cut_entropy"]=max(float(entropy(density(states,g)).max()) for g in cfg["diagnostics"]["cuts"])
            assert max(result["max_connected"],result["max_cut_entropy"])<2e-12
        (OUT/f"{tag}_circuit.txt").write_text(str(qc.draw(output="text",fold=-1)))
        checks.append(result)
    pd.DataFrame(checks).to_csv(OUT/"circuits.csv",index=False)
    for fold in EV:
        roles={r:load(fold,r) for r in ("train","calibration","evaluation")}
        for key in ("patch_id","scene_id","event_id","geography","catalog_s1_datetime"):
            sets=[set(d["manifest"][key]) for d in roles.values()]
            assert len(set.union(*sets))==sum(map(len,sets))
        data=roles["evaluation"]; m=model("E0")
        with np.load(b.r0(fold,7,1000),allow_pickle=False) as f:
            m.theta=f["theta"].copy()
        z,_=e.collect(m,data); accelerated+=m.circuit_count
        src=b.ref(fold,7); pred=pd.read_csv(src/"evaluation_predictions.csv")
        np.testing.assert_allclose(z,np.load(src/"improved_evaluation_observables.npy"),rtol=0,atol=2e-12)
        for i in range(1,5):
            p=e.readout.probs(z[:,0]) if i==1 else joblib.load(src/f"Q{i}.joblib").predict_proba(features(z,f"M{i}"))[:,1]
            np.testing.assert_allclose(p,pred[pred.model==f"Q{i}"].probability,rtol=0,atol=2e-12)
    for tag in TAGS:
        B.set_seed(7)
        m=model(tag)
        for step in range(1,4): e.update(m,train,step)
        path=OUT/f"restart_{tag}.npz"
        e.save_checkpoint(path,m,[{"step":3}],0.)
        restored=model(tag);ARCH.load_checkpoint(path,restored)
        for step in range(4,7): e.update(restored,train,step)
        state=np.random.get_state()
        with ProcessPoolExecutor(max_workers=2) as pool:
            outputs=[pool.submit(kernel,2,tag) for _ in range(2)]
            for f in outputs:
                theta2,rng=f.result()
                np.testing.assert_array_equal(restored.theta,theta2)
                assert ARCH.reference.same_state(state,rng)
    write(OUT/"inputs_sha256.json",checked)
    write(OUT/"verification.json",dict(accelerated=accelerated,qiskit=65,restart=5*18*512,verified=True))
    print("All Qiskit, factorization, archived replay, and exact parallel restart checks passed.",flush=True)


def features(z,head):
    zz=z[:,9:]; zi=z[:,1:9]
    if head=="M2": return z[:,0:1]
    if head=="M3": return zi
    prod=zi[:,L]*zi[:,R]
    return np.column_stack((zi,{"M4":zz,"M5":prod,"M6":zz-prod}[head]))


def training(fold,tag):
    # Reuse the checksum-verified paired optimizer without altering archived sources.
    prior=e.model
    e.model=lambda _:model(tag)
    b.dest=lambda f,s:dest(f,tag)
    try:
        b.training(fold,7)
    finally:
        e.model=prior


def job(work):
    fold,tag=work
    assert all(x["num_threads"]==1 for x in threadpool_info())
    t=perf_counter()
    with (OUT/"logs"/f"fit-{fold}-{tag}.log").open("a",buffering=1) as f,redirect_stdout(f),redirect_stderr(f):
        training(fold,tag)
    return dict(fold=fold,architecture=tag,wall_s=perf_counter()-t,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run():
    for filename,digest in json.loads((OUT/"inputs_sha256.json").read_text()).items():
        assert sha(filename)==digest,filename
    (OUT/"logs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[]
        for r in pool.map(job,[(fold,tag) for fold in EV for tag in TAGS[1:]]):
            rows.append(r);print(r,flush=True)
    pd.DataFrame(rows).to_csv(OUT/"train_resources.csv",index=False)


if __name__=="__main__":
    {"verify":verify,"run":run}[sys.argv[1]]()
