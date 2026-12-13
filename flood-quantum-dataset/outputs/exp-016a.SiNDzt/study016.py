"""Aer MPS verification and bounded, resumable reference replay."""
import json,sys,time,resource,hashlib,re,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
OUT=Path(__file__).resolve().parent
REF=OUT.parent/'exp-015c.3rcpvC'
sys.path.insert(0,str(REF))
import dense015c as src
import production015c as prod
from dense015c import np,pd,old,joblib,perf_counter
from audit015 import metrics,decisions
import qiskit_aer
from qiskit_aer import AerSimulator
from qiskit_aer.library import SaveMatrixProductState
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

CFG=json.loads((OUT/'config.json').read_text())
EVENTS=src.events
NS=(8,16)
HEADS=('M4','M5','std-H7','std-H8','raw-H7','raw-H8')
JOBS=[(f,n) for n in NS for f in EVENTS]
ORDERS=CFG['orders']
TOL=CFG['thresholds']
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    tmp=path.with_name(path.name+'.partial')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
def csv(name,rows):
    p=OUT/f'{name}.csv';tmp=p.with_suffix('.partial')
    pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(p)
def rss():return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def mem():
    return {k:int(v.split()[0]) for k,v in [x.split(':',1) for x in Path('/proc/meminfo').read_text().splitlines()] if k in ('MemTotal','MemAvailable')}
def safe():
    m=mem()
    if m['MemAvailable']<m['MemTotal']*.25:raise RuntimeError('Reserved RAM headroom reached')
    if (OUT/'deadline.json').exists() and time.time()>=json.loads((OUT/'deadline.json').read_text())['deadline']:
        raise TimeoutError('Two-hour production budget reached')
def order(n,key):
    a,b=src.cfg['region_grids'][str(n)]
    if key=='row-major':return list(range(n))
    if key=='column-major':return [i*b+j for j in range(b) for i in range(a)]
    if key=='serpentine':return [i*b+j for i in range(a) for j in (range(b) if i%2==0 else range(b-1,-1,-1))]
    g=np.zeros((n,n),int)
    for u,v in src.edge_list(n):g[u,v]=g[v,u]=1
    return reverse_cuthill_mckee(csr_matrix(g),symmetric_mode=True).tolist()
def theta(f,n):
    with np.load(prod.root(f,n)/'step_1000.npz',allow_pickle=False) as z:
        assert int(z['step'])==1000
        return z['theta']
def heads(f,n):
    return {tag:joblib.load(prod.root(f,n)/f'{tag}.joblib') for tag in HEADS}
def probability(f,n,x,y,h):
    z=y[:,1:n+1];j=y[:,n+1:]
    l,r=np.array(src.edge_list(n)).T;p=z[:,l]*z[:,r]
    output={}
    for tag,(clf,scale) in h.items():
        if tag=='M4':v=np.column_stack([z,j])
        elif tag=='M5':v=np.column_stack([z,p])
        else:v=np.column_stack([x,z,j if tag.endswith('H8') else p])
        output[tag]=clf.predict_proba(v if scale is None else scale.transform(v))[:,1]
    return output
def restore(payload,order0):
    tensors,singular=payload
    # Sequential tensor contraction produces axes in physical-site order.
    arr=np.ones((1,1),complex)
    for i,pair in enumerate(tensors):
        arr=np.stack((arr@pair[0],arr@pair[1]),axis=1).reshape(-1,pair[0].shape[1])
        if i<len(singular):arr*=singular[i]
    inv=np.argsort(order0)
    return arr.reshape([2]*len(order0)).transpose(inv[::-1]).reshape(-1)
class MPS:
    def __init__(self,n,key,cap=None):
        self.n=n;self.key=key;self.order=order(n,key)
        self.sites=np.argsort(self.order).tolist()
        start=perf_counter()
        self.engine=AerSimulator(**{**CFG['exact'],'matrix_product_state_max_bond_dimension':cap})
        self.init_s=perf_counter()-start
        self.dense=src.Dense(n)
    def run(self,X,th,h=None,fold=2):
        safe();start=perf_counter();circs=[]
        for x in X:
            q=src.circuit(self.n,x,th)
            z=q.copy_empty_like()
            z.compose(q,self.sites,inplace=True)
            z.append(SaveMatrixProductState(self.n,label='mps'),z.qubits)
            circs.append(z)
        comp=perf_counter()-start;start=perf_counter()
        result=self.engine.run(circs,shots=1).result()
        runtime=perf_counter()-start;start=perf_counter()
        obs=[];bonds=[];traces=[];norms=[]
        for i in range(len(circs)):
            payload=result.data(i)['mps']
            bonds.append([len(v) for v in payload[1]])
            traces.append(result.results[i].metadata.get('MPS_log_data',''))
            state=restore(payload,self.order)
            norms.append(abs(np.vdot(state,state).real-1))
            obs.append(abs(state)**2@self.dense.signs)
        obs=np.stack(obs)
        extraction=perf_counter()-start
        start=perf_counter();pr=probability(fold,self.n,X,obs,h) if h else {}
        return obs,pr,dict(init_s=self.init_s,construct_s=comp,evolution_snapshot_s=runtime,extract_s=extraction,
                            predict_s=perf_counter()-start,rss_kib=rss(),bonds=bonds,max_norm_error=max(norms),
                            mps_logs=traces)
def dense(f,n,x,th,h=None):
    safe();start=perf_counter();model=src.Dense(n);initial=perf_counter()-start
    evolution=extract=0.;values=[]
    for i in range(0,len(x),64):
        s,_,enc=model.encode(x[i:i+64]);s,ev=model.evolve(s,th)
        y,ex=model.observe(s);evolution+=enc+ev;extract+=ex;values.append(y)
    y=np.concatenate(values);t=perf_counter()
    pr=probability(f,n,x,y,h) if h else {}
    return y,pr,dict(init_s=initial,construct_s=0.,evolution_snapshot_s=evolution,extract_s=extract,predict_s=perf_counter()-t,
                     rss_kib=rss(),bonds=[],mps_logs=[])
def grouping(o,n):
    z=o[:,1:n+1];j=o[:,n+1:];l,r=np.array(src.edge_list(n)).T;p=z[:,l]*z[:,r]
    return {'Z':z,'ZZ':j,'product':p,'connected':j-p}
def archive():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    hashes={}
    for line in (REF/'SHA256SUMS').read_text().splitlines():
        h,q=line.split(maxsplit=1);p=REF/q.lstrip('*')
        assert sha(p)==h,p
        hashes[str(p)]=h
    for q,h in json.loads((REF/'input_sha256.json').read_text()).items():assert sha(q)==h,q;hashes[q]=h
    for q in ('config.json','study016.py','run.sh'):hashes[str(OUT/q)]=sha(OUT/q)
    save(OUT/'inputs_sha256.json',hashes)
    save(OUT/'environment.json',dict(aer=qiskit_aer.__version__,options=str(AerSimulator(**CFG['exact']).options)))
    rows=[]
    for n in NS:
        for k in ORDERS:
            o=order(n,k);inv=np.argsort(o);sep=[int(abs(inv[l]-inv[r])) for l,r in src.edge_list(n)]
            rows.append(dict(N=n,ordering=k,sites=' '.join(map(str,o)),bandwidth=max(sep),mean_edge_separation=np.mean(sep),
                             edge_separation=' '.join(map(str,sep))))
    csv('orders',rows)
def numerical():
    rows=[];rng=np.random.default_rng(1601)
    for f,n in JOBS:
        x0=old.load(f,n,'train')['X'];h=heads(f,n)
        for label,x,t in [('zero',np.zeros((1,n),np.float32),src.init(n)),
                          ('random',rng.normal(size=(2,n)).astype(np.float32),rng.uniform(-1,1,(3,n,3)).astype(np.float32)),
                          ('trained',x0[[25,193,555,1601]],theta(f,n))]:
            dc,dp,_=dense(f,n,x,t,h)
            for key in ORDERS:
                m,mp,res=MPS(n,key).run(x,t,h,f)
                e={k:float(abs(v-grouping(dc,n)[k]).max()) for k,v in grouping(m,n).items()}
                e['probability']=max(float(abs(mp[k]-dp[k]).max()) for k in HEADS)
                assert max(e.values())<=1e-8,(f,n,label,key,e)
                assert res['max_norm_error']<=1e-8
                rows.append(dict(event=EVENTS[f],N=n,case=label,ordering=key,**e,norm_error=res['max_norm_error'],
                                 largest_bond=max(map(max,res['bonds']))))
    csv('numerical',rows)
    print(f'{len(rows)} training-only ordering and reference checks passed.',flush=True)
if __name__=='__main__':{'archive':archive,'numerical':numerical}[sys.argv[1]]()
