"""Training-only reduced-state diagnostics, exact E1 replay, and controlled timing."""
import json,resource
from time import perf_counter

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_info

import run012b as r
import heads012b as h
import analytic_e1 as analytic
p,e=r.p,r.e
OUT=r.OUT
LABELS=e.readout.M_NAMES[1:]


def stored(f,s,t,role):
    if t=="E0":
        src=r.b.ref(f,s)
    elif (f,s) in r.PILOT:
        src=r.prior(f,t)
    else:
        src=r.dest(f,s,t)
    name="evaluation_observables.npy" if role=="evaluation" else "fit_observables.npz"
    path=src/(("improved_" if t=="E0" else "")+name)
    if role=="evaluation": return np.load(path,allow_pickle=False)
    with np.load(path,allow_pickle=False) as z: return z[role]


def state_metrics(state):
    sq=np.stack([p.density(state,[i]) for i in range(8)],axis=1)
    cuts=np.stack([p.density(state,g) for g in ([0,2,4,6],[0,1,2,3])],axis=1)
    pair=np.stack([p.density(state,g) for g in p.EDGES["E0"]],axis=1)
    single=np.column_stack([p.entropy(sq[:,i]) for i in range(8)])
    H=np.column_stack([p.entropy(cuts[:,i]) for i in range(2)])
    neg=np.column_stack([np.maximum(-np.linalg.eigvalsh(pair[:,j].reshape(-1,2,2,2,2).transpose(0,1,4,3,2).reshape(-1,4,4)),0.).sum(1)
                         for j in range(10)])
    mi=single[:,p.L]+single[:,p.R]-np.column_stack([p.entropy(pair[:,i]) for i in range(10)])
    return sq,cuts,pair,single,H,neg,mi


def measure():
    assert r.sha(OUT/"analytic_e1.py")== (OUT/"analytic_e1.sha256").read_text().split()[0]
    for rel,digest in json.loads((OUT/"evaluation_seal.json").read_text()).items(): assert r.sha(OUT/rel)==digest
    folder=OUT/"reduced_states";folder.mkdir(exist_ok=True)
    info=[]; pairrows=[]; proof=[]; params=[]; diag_cost=dict(density_states=0,analytical_rows=0,product_rows=0)
    for f,s,t in r.ALL:
        tr=r.load(f,"train")
        idx=np.random.default_rng(1204).choice(4000,64,replace=False)
        x=tr["X"][idx]
        for step in (0,1000):
            q=r.model(f,s,t,step)
            state=q.states(x);diag_cost["density_states"]+=q.circuit_count
            sq,cuts,pair,H,h2,neg,mi=state_metrics(state)
            z=abs(state)**2@e.SIGN
            conn=p.features(z,"M6")[:,8:]
            zz=z[:,1:]
            sv=np.linalg.svd(zz-zz.mean(0),compute_uv=False)
            w=sv**2/(sv**2).sum(); w=w[w>0]
            rank=np.exp(-(w*np.log(w)).sum())
            cov=np.cov(zz,rowvar=False)
            np.savez_compressed(folder/f"{f}-{s}-{t}-{step}.npz",single=sq,cuts=cuts,pairs=pair,observables=z,
                                entropy=H,cut_entropy=h2,negativity=neg,mutual_information=mi,connected=conn,
                                covariance=cov,singular=sv,patch_id=tr["manifest"].iloc[idx].patch_id.to_numpy(dtype=str))
            common=dict(fold=f,event=r.EV[f],seed=s,architecture=t,step=step)
            info.append(dict(**common,single_mean=H.mean(),single_max=H.max(),left_right=h2[:,0].mean(),
                             top_bottom=h2[:,1].mean(),negativity=neg.mean(),mutual_information=mi.mean(),
                             absolute_connected=np.abs(conn).mean(),effective_rank=rank))
            for j,edge in enumerate(p.EDGES["E0"]):
                pairrows.append(dict(**common,edge=str(edge),mean_negativity=neg[:,j].mean(),
                                     mean_information=mi[:,j].mean(),mean_connected=conn[:,j].mean(),
                                     abs_connected=np.abs(conn[:,j]).mean()))
            if t=="E1":
                matrix=analytic.coefficients(q.theta)
                norm=(matrix**2).sum(1)
                analytical=analytic.observables(x,matrix,p.L,p.R)
                pp=p.product_obs(x,q.theta)
                tensor=p.tensor(p.product(x,q.theta))
                diag_cost["analytical_rows"]+=len(x);diag_cost["product_rows"]+=2*len(x)
                errors=dict(norm_error=float(abs(norm-1).max()),full_obs_error=float(abs(z-analytical).max()),
                            product_obs_error=float(abs(pp-analytical).max()),
                            full_state_factor_error=float(abs(tensor-state).max()),
                            max_entropy=float(max(abs(H).max(),abs(h2).max())),
                            max_connected=float(abs(conn).max()),max_negativity=float(neg.max()),max_information=float(abs(mi).max()))
                assert max(errors.values())<2e-12,errors
                proof.append(dict(**common,role="training_subset",**errors))
                for i,(a,b,c) in enumerate(matrix): params.append(dict(**common,qubit=i,a=a,b=b,c=c))
        if t!="E1":continue
        # Frozen analytical implementation, compared to persisted observables and heads without refitting.
        path=r.prior(f,t) if (f,s) in r.PILOT else r.dest(f,s,t)
        matrix=analytic.coefficients(q.theta)
        for role in ("train","calibration","evaluation"):
            data=r.load(f,role)
            n=len(data["X"]);diag_cost["analytical_rows"]+=n
            transformed=analytic.observables(data["X"],matrix,p.L,p.R)
            original=stored(f,s,t,role)
            delta=float(abs(original-transformed).max())
            assert delta<2e-12
            a,b=h.predict(f,s,t,transformed,h.HEADS)[0],h.predict(f,s,t,original,h.HEADS)[0]
            if role!="train":
                saved=e.read(path/f"{role}_predictions.csv")
                for head in h.HEADS:
                    frame=saved[saved.model==head]
                    np.testing.assert_array_equal(frame.patch_id,data["manifest"].patch_id)
                    np.testing.assert_allclose(frame.probability,b[head],rtol=0,atol=2e-12)
                    b[head]=frame.probability.to_numpy()
            for head in h.HEADS:
                diff=float(abs(a[head]-b[head]).max())
                # The legacy fixed sigmoid explicitly rounds mean Z to float32.
                assert diff<=(2e-7 if head=="M1" else 2e-10)
                proof.append(dict(fold=f,event=r.EV[f],seed=s,architecture=t,step=1000,role=role,
                                  head=head,full_obs_error=delta,prediction_error=diff))
    for name,rows in {"entanglement":info,"pair_entanglement":pairrows,"analytic_equivalence":proof,
                      "analytic_coefficients":params}.items():
        pd.DataFrame(rows).to_csv(OUT/f"{name}.csv",index=False)
    return diag_cost


def timing():
    assert all(a["num_threads"]==1 for a in threadpool_info())
    train=r.load(2,"train"); seed=11831
    p.B.set_seed(seed);x,_=p.B.sample_minibatch(train["X"],train["y"],256)
    angles=r.model(2,7,"E0",1000).theta
    abc=analytic.coefficients(angles)
    rows=[]
    for op in ("evolution","observable","spsa"):
        modes=[*r.TAGS]
        if op!="spsa": modes.append("E1 product")
        if op=="observable": modes.append("E1 analytic")
        for j in range(15):
            for tag in (modes if j%2==0 else modes[::-1]):
                m=None if " " in tag else p.model(tag)
                if m is not None: m.theta=angles.copy()
                p.B.set_seed(seed)
                tick=perf_counter()
                if tag=="E1 product":
                    if op=="evolution":p.product(x,angles)
                    else:p.product_obs(x,angles)
                elif tag=="E1 analytic":analytic.observables(x,abc,p.L,p.R)
                elif op=="evolution":m.states(x)
                elif op=="observable":e.obs(m,x)
                else:e.update(m,train,500)
                rows.append(dict(architecture=tag,operation=op,trial=j,warmup=j<3,seconds=perf_counter()-tick,
                                 full_states=m.circuit_count if m is not None else 0,
                                 product_inputs=len(x) if tag=="E1 product" else 0,
                                 analytic_inputs=len(x) if tag=="E1 analytic" else 0))
    d=pd.DataFrame(rows);d.to_csv(OUT/"timing_trials.csv",index=False)
    d[~d.warmup].groupby(["architecture","operation"]).seconds.agg(
        median="median",q25=lambda s:s.quantile(.25),q75=lambda s:s.quantile(.75),sd="std").to_csv(OUT/"timing_summary.csv")
    return dict(timing_full_states=int(d.full_states.sum()),timing_product_rows=int(d.product_inputs.sum()),
                timing_analytic_rows=int(d.analytic_inputs.sum()),peak_diagnostics_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__=="__main__":
    r.write(OUT/"diagnostic_cost.json",{**measure(),**timing()})
