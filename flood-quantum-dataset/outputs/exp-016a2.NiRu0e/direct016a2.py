"""Direct MPS checks with isolated, atomic task records."""
import fcntl
import itertools
import os
import platform
from pathlib import Path
import sys

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / 'exp-016a.SiNDzt'
sys.path.insert(0, str(PREVIOUS))

from steps016 import row_ids
import study016 as ref
from study016 import (AerSimulator, EVENTS, HEADS, JOBS, NS, ORDERS, dense, grouping,
                      heads, json, mem, np, old, order, pd, perf_counter, probability,
                      restore, rss, save, sha, src, theta, time)
from qiskit import QuantumCircuit
from qiskit.quantum_info import Pauli
from qiskit_aer.library import SaveExpectationValue, SaveMatrixProductState

TOL = 1e-8
Z_GATE = Pauli('Z')
ZZ_GATE = Pauli('ZZ')


def environments(pair, env, forward=True, signed=False):
    a, b = pair
    if forward:
        a, b = a.conj().T, b.conj().T
    plus, minus = a @ env @ a.conj().T, b @ env @ b.conj().T
    return plus - minus if signed else plus + minus


def direct(payload, sites, edges):
    """Insert the right-hand Schmidt vector once per site, then contract double layers."""
    gamma, lambdas = payload
    n = len(gamma)
    tensors = [tuple(a * lambdas[i] for a in pair) if i < n - 1 else pair
               for i, pair in enumerate(gamma)]
    scalar = np.ones((1, 1), dtype=complex)
    left, right = [scalar], [scalar] * (n + 1)
    for pair in tensors:
        left.append(environments(pair, left[-1]))
    for i in reversed(range(n)):
        right[i] = environments(tensors[i], right[i + 1], forward=False)
    norm = float(left[-1][0, 0].real)
    intervals = {}
    for k, (a, b) in enumerate(edges):
        i, j = sorted((sites[a], sites[b]))
        intervals.setdefault(i, {})[j] = k
    singles = np.empty(n)
    joints = np.empty(len(edges))
    for logical, i in enumerate(sites):
        env = environments(tensors[i], left[i], signed=True)
        singles[logical] = np.einsum('ij,ji->', env, right[i+1]).real
        targets = intervals.get(i, {})
        for j in range(i+1, max(targets, default=i)+1):
            if j in targets:
                signed = environments(tensors[j], env, signed=True)
                joints[targets[j]] = np.einsum('ij,ji->', signed, right[j+1]).real
            if j < max(targets):
                env = environments(tensors[j], env)
    return np.r_[singles.mean(), singles, joints], norm


def safety():
    memory = mem()
    if memory['MemAvailable'] < memory['MemTotal'] * .25:
        raise RuntimeError('25% RAM reserve breached')
    if remaining() <= 0:
        raise TimeoutError('two-hour production budget exhausted')


def remaining():
    return 7200 - (time.time() - int((OUT / 'start_epoch').read_text()))


class Simulator:
    def __init__(self, n, key, cap=None, cutoff=0, logs=False):
        self.n = n
        self.order = order(n, key)
        self.sites = np.argsort(self.order).tolist()
        self.edges = src.edge_list(n)
        self.options = dict(ref.CFG['exact'], matrix_product_state_max_bond_dimension=cap,
                            matrix_product_state_truncation_threshold=cutoff, mps_log_data=logs)
        self.engine = AerSimulator(**self.options)

    def circuit(self, original, mode):
        q = original.copy_empty_like()
        q.compose(original, self.sites, inplace=True)
        if mode in ('native', 'cross'):
            for i, site in enumerate(self.sites):
                q.append(SaveExpectationValue(Z_GATE, label=f'z{i}'), [site])
            for i, (a,b) in enumerate(self.edges):
                q.append(SaveExpectationValue(ZZ_GATE, label=f'zz{i}'), [self.sites[a],self.sites[b]])
            q.append(SaveExpectationValue(Pauli('I'), label='norm'), [self.sites[0]])
        if mode in ('direct', 'cross', 'reconstruct'):
            q.append(SaveMatrixProductState(self.n, label='mps'), q.qubits)
        return q

    def run(self, circuits, mode, x=None, h=None, f=None, signs=None):
        safety()
        start = perf_counter()
        compiled = [self.circuit(q, mode) for q in circuits]
        build = perf_counter() - start
        start = perf_counter()
        result = self.engine.run(compiled, shots=1).result()
        run_seconds = perf_counter() - start
        if not result.success:
            raise RuntimeError(result.status)
        start = perf_counter()
        data = [result.data(i) for i in range(len(compiled))]
        retrieve = perf_counter() - start
        auxiliary, obs, norms, spectra = [], [], [], []
        reconstruct_seconds = extract_seconds = 0.
        for record in data:
            if 'mps' in record:
                payload = record['mps']
                spectra.append(payload[1])
                if mode == 'reconstruct':
                    start = perf_counter()
                    state = restore(payload, self.order)
                    reconstruct_seconds += perf_counter() - start
                    start = perf_counter()
                    vector, norm = abs(state)**2 @ signs, np.vdot(state,state).real
                else:
                    start = perf_counter()
                    vector, norm = direct(payload, self.sites, self.edges)
                extract_seconds += perf_counter()-start
                obs.append(vector)
                norms.append(float(norm))
            if 'norm' in record:
                start = perf_counter()
                z = np.array([record[f'z{i}'] for i in range(self.n)])
                zz = [record[f'zz{i}'] for i in range(len(self.edges))]
                vector = np.r_[z.mean(),z,zz]
                extract_seconds += perf_counter() - start
                if mode == 'native':
                    obs.append(vector)
                    norms.append(record['norm'])
                else:
                    auxiliary.append(vector)
            if mode == 'identity':
                norms.append(record['identity'])
        start = perf_counter()
        obs = np.asarray(obs)
        pred = probability(f,self.n,x,obs,h) if h is not None and len(obs) else {}
        predict = perf_counter()-start
        meta = dict(build_s=build, aer_s=run_seconds, aer_reported_s=result.time_taken,
                    result_access_s=retrieve, reconstruct_s=reconstruct_seconds, extract_s=extract_seconds,
                    predict_s=predict, rss_kib=rss())
        return obs,pred,np.asarray(norms),spectra,meta, np.asarray(auxiliary)


def analytical():
    rows = []
    for key, kind in itertools.product(ORDERS, ('product','bell','GHZ')):
        q = QuantumCircuit(8)
        z = np.ones(8)
        random_sites = set()
        if kind == 'product':
            q.x(4)
            z[4] = -1
        else:
            random_sites = {0, 4} if kind == 'bell' else set(range(8))
            q.h(0)
            for s in sorted(random_sites - {0}):
                q.cx(0,s)
            z[list(random_sites)] = 0
        sim = Simulator(8,key)
        sim.edges = sorted(set(sim.edges + [(0,7),(0,4),(2,6)]))
        zz = [1 if {a,b} <= random_sites else z[a]*z[b] for a,b in sim.edges]
        expected = np.r_[z.mean(),z,zz]
        obs,_,norm,_,_,native=sim.run([q],'cross')
        error = float(max(np.abs(obs-expected).max(),np.abs(native-expected).max(),np.abs(norm-1).max()))
        assert error <= TOL, (key,kind,error)
        rows.append(dict(ordering=key,case=kind,error=error))
    return rows


def compare(test, truth, p, q, n):
    a,b=grouping(test,n),grouping(truth,n)
    return {**{k:float(np.abs(a[k]-b[k]).max()) for k in a},
            'probability':max(float(np.abs(p[k]-q[k]).max()) for k in HEADS)}


def numerical(job):
    f,n,key,label = job
    rng = np.random.default_rng(1601)
    for ef,en in JOBS:
        x = rng.normal(size=(2,en)).astype(np.float32)
        t = rng.uniform(-1,1,(3,en,3)).astype(np.float32)
        if (f,n)==(ef,en):
            break
    if label=='zero':
        x,t = np.zeros((1,n),np.float32),src.init(n)
    if label=='trained':
        x,t = old.load(f,n,'train')['X'][[25,193,555,1601]],theta(f,n)
    h = heads(f,n)
    truth,p,_ = dense(f,n,x,t,h)
    circuit = [src.circuit(n,xi,t) for xi in x]
    sim = Simulator(n,key)
    obs,pred,norm,_,_,native = sim.run(circuit,'cross',x,h,f)
    previous,pp,_,_,_,_ = sim.run(circuit,'reconstruct',x,h,f,src.Dense(n).signs)
    nativep = probability(f,n,x,native,h)
    result = [dict(event=EVENTS[f],N=n,ordering=key,case=label,reference=name,**compare(a,b,ap,bp,n))
              for name,a,b,ap,bp in [('direct-dense',obs,truth,pred,p),('native-dense',native,truth,nativep,p),
                                    ('direct-previous',obs,previous,pred,pp),('native-direct',native,obs,nativep,pred)]]
    for row in result:
        row['norm_error'] = float(np.abs(norm-1).max())
        assert max(row[k] for k in ('Z','ZZ','product','connected','probability','norm_error')) <= TOL,row
    return result


def task(name, fn):
    path = OUT/'tasks'/f'{name}.json'
    if path.exists():
        return json.loads(path.read_text())
    safety()
    value = fn()
    save(path,value)
    print(name, flush=True)
    return value


def verify():
    from concurrent.futures import ProcessPoolExecutor
    task('analytical',analytical)
    jobs=[(f,n,k,c) for f,n in JOBS for k in ORDERS for c in ('zero','random','trained')]
    def name(j):
        return 'numerical_'+'_'.join(map(str,j))
    with ProcessPoolExecutor(max_workers=3) as pool:
        pending = {j:pool.submit(numerical,j) for j in jobs if not (OUT/'tasks'/f'{name(j)}.json').exists()}
        rows = [r for j in jobs for r in task(name(j),lambda:pending[j].result())]
    pd.DataFrame(rows).to_csv(OUT/'numerical.csv',index=False)
    repeat=(2,8,'row-major','trained')
    assert numerical(repeat)==json.loads((OUT/'tasks'/f'{name(repeat)}.json').read_text())
    save(OUT/'verification.json',dict(checks=len(jobs),comparisons=len(rows),analytical=12,deterministic_task=name(repeat)))
    print('All numerical checks passed',flush=True)


def main():
    assert Path(sys.prefix).name=='region_quantum'
    with (OUT/'production.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        globals()[sys.argv[1]]()


if __name__=='__main__':
    main()
