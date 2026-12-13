"""Exact dense E0 simulator generalized from the archived batched kernel."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
B=OUT.parent/'exp-015b.8bRlVx'
sys.path.insert(0,str(B))
import study015 as old
from study015 import np,pd,joblib,perf_counter,read,sha,threadpool_info,resource
from time import process_time
from sklearn.metrics import log_loss
import json
cfg=read(OUT/'config.json')
events={int(k):v for k,v in cfg['events'].items()}
engine=old.p.ARCH
native=engine.BatchedVQC
gate=old.p.gate
sigmoid=engine.base.sigmoid
micro=cfg['execution']['microbatch']

def edge_list(n):
    a,b=cfg['region_grids'][str(n)]
    return [(r*b+c,r*b+c+1) for r in range(a) for c in range(b-1)]+[(r*b+c,(r+1)*b+c) for r in range(a-1) for c in range(b)]

def init(n):
    return np.random.RandomState(7).uniform(-.05,.05,(3,n,3)).astype(np.float32)

class Dense:
    def __init__(self,n):
        self.n=n
        self.index=np.arange(2**n)
        ii=self.index.copy()
        self.edges=edge_list(n)
        for a,b in self.edges:ii^=((ii>>a)&1)<<b
        self.permutation=np.argsort(ii)
        zs=np.column_stack([1-2*((self.index>>q)&1) for q in range(n)]).astype(float)
        js=np.column_stack([zs[:,i]*zs[:,j] for i,j in self.edges])
        self.signs=np.ascontiguousarray(np.column_stack((zs.mean(1),zs,js)))
        self.zmean=self.signs[:,0].copy()

    def encode(self,x):
        u=(np.float32(.25)*x).astype(np.float32).astype(float)
        t=perf_counter()
        s=np.ones((len(x),1),np.complex128)
        allocation=perf_counter()-t
        t=perf_counter()
        for k in range(self.n):
            a=u[:,k,None]
            ph=np.exp(.25j*a)
            s=np.concatenate((s*(np.cos(a/2)*ph.conjugate()),s*(np.sin(a/2)*ph)),axis=1)
        return s,allocation,perf_counter()-t

    def evolve(self,encoded,theta):
        t=perf_counter()
        s=encoded
        for layer in theta.astype(float):
            for q,(a,b,c) in enumerate(layer):
                s=np.einsum("ij,nbjk->nbik",gate(a,b,c),s.reshape(len(s),-1,2,1<<q)).reshape(len(s),2**self.n)
            s=s[:,self.permutation].copy(order='C')
        return s,perf_counter()-t

    def observe(self,s,full=True):
        t=perf_counter()
        mag=s.real**2+s.imag**2
        return mag@(self.signs if full else self.zmean),perf_counter()-t

    def batch(self,x,theta,full=True):
        s,a,b=self.encode(x)
        final,c=self.evolve(s,theta)
        y,d=self.observe(final,full)
        return y,(a,b,c,d)

    def infer(self,x,theta,full=True,block=micro):
        y=[self.batch(x[i:i+block],theta,full)[0] for i in range(0,len(x),block)]
        return np.concatenate(y)

    def update(self,x,y,theta,delta,step,block=micro):
        at,ct=schedule(step)
        # Cache encoded inputs for both +/- calls in each microbatch. Join all
        # probabilities before computing each loss, preserving the 256-row objective.
        pp=[];pm=[]
        plus=(theta+ct*delta).astype(np.float32)
        minus=(theta-ct*delta).astype(np.float32)
        for i in range(0,len(x),block):
            p=self.encode(x[i:i+block])[0]
            s=self.evolve(p,plus)[0]
            pp.append(self.observe(s,False)[0])
            del s
            s=self.evolve(p,minus)[0]
            pm.append(self.observe(s,False)[0])
            del s,p
        ls=[float(log_loss(y,sigmoid(2*np.concatenate(v).astype(np.float32)),labels=[0,1])) for v in (pp,pm)]
        gh=(ls[0]-ls[1])/(2*ct)*delta
        return (theta-at*gh).astype(np.float32),float(np.mean(ls)),float(np.linalg.norm(gh))

def schedule(t):
    # Use the exact archive effective step passed to spsa_step, including step 121.
    at=.15/(t+1)**.602 if t<=120 else (.15/122**.602)*(122/(t+1))**.3
    a=.15 if t<=121 else at*(t+1)**.602
    return a/(t+1)**.602,.07/(t+1)**.101

def stream(n):
    # Separate logical streams: batch positions equal archived R8 throughout.
    batch_rng=np.random.RandomState(7);step_rng=np.random.RandomState(7)
    batch_rng.uniform(-.05,.05,(3,8,3))
    step_rng.uniform(-.05,.05,(3,n,3))
    samples=[];draws=[]
    for i in range(1000):
        ix=batch_rng.choice(4000,256,replace=False)
        batch_rng.choice([-1.,1.],size=(3,8,3))
        step_rng.choice(4000,256,replace=False)
        delta=step_rng.choice([-1.,1.],size=(3,n,3)).astype(np.float32)
        samples.append(ix);draws.append(delta)
    return np.asarray(samples),np.asarray(draws)

def circuit(n,x,t):
    from qiskit import QuantumCircuit
    a=QuantumCircuit(n)
    angle=(np.float32(.25)*x).astype(np.float32).astype(float)
    for i,v in enumerate(angle):
        a.ry(v,i);a.rz(.5*v,i)
    for layer in t.astype(float):
        for q,(rx,ry,rz) in enumerate(layer):
            a.rx(rx,q);a.ry(ry,q);a.rz(rz,q)
        for q,r in edge_list(n):a.cx(q,r)
    return a
