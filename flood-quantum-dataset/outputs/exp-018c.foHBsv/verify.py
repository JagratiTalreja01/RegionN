"""Independent scalar audit of the saved primary estimates."""
from audit import O,B,A,PROD,write,gate,read,sha,matches
import csv, itertools, math
from collections import Counter
import joblib
import numpy as np

def main():
    gate()
    shots=list(itertools.chain.from_iterable(read(B/f'{s}-raw.json') for s in ('controls','e0')))
    records=read(A/'pilot_manifest.json')['circuits']
    summary=read(O/'patches.json')
    lookup={(v['circuit'],v['observable']):v for v in csv.DictReader((O/'observables.csv').open())}
    full={(v['circuit'],v['basis']):v for v in csv.DictReader((O/'bitstrings.csv').open())}
    edges=[(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(2,4),(3,5),(4,6),(5,7)]
    it=[(i,) for i in range(8)]+edges
    def moment(seq,idx):
        return math.fsum((-1)**sum(int(b[7-i]) for i in idx)*p for b,p in seq.items())
    control=[Counter(r['shots']) for r in shots[:2]]
    rates=[[(1-(1-2*k)*moment({b:n/4096 for b,n in h.items()},(i,)))/2 for i in range(8)] for k,h in enumerate(control)]
    for row in csv.DictReader((O/'control-wires.csv').open()):
        k,i=int(row['control']),int(row['logical'])
        matches(rates[k][i],float(row['rate']))
    max_err=0.
    for s,m,r in zip(shots[2:],records[2:],summary,strict=True):
        name=s['circuit']
        h={b:n/4096 for b,n in Counter(s['shots']).items()}
        code=list(map('{:08b}'.format,range(256)))
        p=dict(zip(code,m['probabilities'],strict=True))
        q={b:math.fsum(p[t]*math.prod((rates[int(x)][7-i] if x!=y else 1-rates[int(x)][7-i])
                  for i,(x,y) in enumerate(zip(t,b,strict=True))) for t in code) for b in code}
        aa,bb=rates
        u=1-np.array(aa)-np.array(bb)
        d=np.array(bb)-np.array(aa)
        hz=np.array([moment(h,(i,)) for i in range(8)])
        z=(hz-d)/u
        zz=[(moment(h,(i,j))-d[j]*(hz[i]-d[i])-d[i]*(hz[j]-d[j])-d[i]*d[j])/(u[i]*u[j]) for i,j in edges]
        modes={'ideal':p,'independent':q,'hardware':h}
        for k,(src,dst) in enumerate([(x['reference'],x['comparison']) for x in r['distributions']][:3]):
            x,y=([modes[t].get(b,0) for b in code] for t in (src,dst))
            md=[(i+j)/2 for i,j in zip(x,y)]
            tv=math.fsum(abs(i-j) for i,j in zip(x,y))/2
            hel=math.sqrt(max(0,1-math.fsum(math.sqrt(i*j) for i,j in zip(x,y))))
            js=math.fsum(s*math.log2(s/t) for v in (x,y) for s,t in zip(v,md) if s>0)/2
            matches([tv,hel,js],r['distributions'][k]['point'])
        for k,dst in modes.items():
            matches([dst.get(b,0) for b in code],[float(full[name,b][k]) for b in code])
        for key,actual in {'ideal':[moment(p,i) for i in it],'hardware':[moment(h,i) for i in it],
                           'independent':[moment(q,i) for i in it],'corrected':np.r_[z,zz]}.items():
            matches(actual,r['results'][key]['observables'])
            delta=np.array(actual)-[moment(p,i) for i in it]
            vals=[np.abs(delta[:8]).mean(),np.abs(delta[8:]).mean(),np.linalg.norm(delta)/math.sqrt(18),np.abs(delta).max()]
            matches(vals,[r['results'][key][x] for x in ['Z_MAE','ZZ_MAE','RMSE','max_abs']])
            clf,sc=joblib.load(PROD/f"outer-{r['fold']:02d}"/'R8'/'M4.joblib')
            v=np.asarray(actual)[None,:]
            prob=float(clf.predict_proba(v if sc is None else sc.transform(v))[0,1])
            matches(prob,r['results'][key]['probability'])
            assert (prob>=r['threshold'])==r['results'][key]['decision']
            max_err=max(max_err,float(np.max(np.abs(np.array(actual)-r['results'][key]['observables']))))
        for label,idx,w in zip([f'Z{i}' for i in range(8)]+[f'Z{i}Z{j}' for i,j in edges],it,r['coefficients']):
            row=lookup[name,label]
            matches((moment(h,idx)-moment(p,idx))*w,float(row['observed_logit_contribution']))
    gate()
    write('independent-verification.json',dict(control_directions=16,training_observables_per_condition=54,
          audited_conditions=['ideal','hardware','independent channel','inverted observables'],
          distance_conventions_verified=True,archive_patch_count=3,maximum_observable_reproduction_error=max_err))

if __name__=='__main__':
    main()
