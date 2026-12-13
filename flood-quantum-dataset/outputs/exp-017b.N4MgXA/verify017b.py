"""Reproduce saved noise metrics using independent estimators."""
from produce017b import *

def alternative(y,p,d):
    x=a.archive.metric(y,p,d)
    pos=y==1
    x.update(sensitivity=float(d[pos].mean()),specificity=float((~d[~pos]).mean()))
    return x

def audit():
    rows=[]
    for f in FOLDS:
        for n in WIDTHS:
            for role in ROLES:
                for scope in ('readout','gate') if n==8 else ('readout',):
                    base=cell(f,n,role,scope)
                    if not (base/'done.json').exists():
                        continue
                    guard()
                    for name,h in json.loads((base/'done.json').read_text()).items():
                        assert sha(base/name)==h
                    record=read(base/'predictions.npz')
                    x=old.load(f,n,role)
                    at=pd.Index(x['manifest'].patch_id).get_indexer(record['ids'])
                    assert np.min(at)>=0 and len(np.unique(at))==len(at)
                    np.testing.assert_array_equal(x['y'][at],record['labels'])
                    y=record['labels']
                    metrics=pd.read_csv(base/'metrics.csv',float_precision='round_trip')
                    for row in metrics.itertuples(index=False):
                        tag=f'{row.arm}_{row.level}_{row.model}'
                        i=CFG['seeds'].index(row.seed)
                        j=int(np.flatnonzero(SHOTS==row.shots)[0])
                        score=record[tag][:,i,j]
                        d=score>=row.threshold
                        exact=record[f'exact_{row.model}']
                        ed=record[f'exact_decision_{row.model}']
                        ideal=record[f'N0_ideal_{row.model}'][:,i,j]
                        d0=ideal>=row.threshold
                        pa=alternative(y,score,d)
                        pe=alternative(y,exact,ed)
                        pi=alternative(y,ideal,d0)
                        residual=max([abs(pa[k]-getattr(row,k)) for k in METRIC]+
                                    [abs(pe[k]-getattr(row,k+'_exact')) for k in METRIC]+
                                    [abs(pi[k]-getattr(row,k+'_ideal')) for k in METRIC]+
                                    [abs(pa[k]-pe[k]-getattr(row,k+'_delta_exact')) for k in METRIC]+
                                    [abs(pa[k]-pi[k]-getattr(row,k+'_delta_ideal')) for k in METRIC]+
                                    [abs(np.mean(d!=ed)-row.disagreement_exact),abs(np.mean(d!=d0)-row.disagreement_ideal)])
                        assert residual<1e-12,residual
                        if row.model=='R5':
                            np.testing.assert_array_equal(score,ideal)
                            np.testing.assert_array_equal(score,exact)
                        rows.append(dict(fold=f,N=n,role=role,scope=scope,arm=row.arm,level=row.level,model=row.model,
                                         shots=row.shots,seed=row.seed,max_metric_residual=residual))
                    print(f'Independently verified {scope} fold {f} R{n} {role}',flush=True)
    save_csv(OUT/'independent_audit.csv',rows)
    save_json(OUT/'independent_audit.json',dict(metric_rows=len(rows),terms=len(rows)*(len(METRIC)*5+2),
              maximum_absolute_residual=max(r['max_metric_residual'] for r in rows),all_classical_probabilities_bitwise_unchanged=True))

if __name__=='__main__':audit()
