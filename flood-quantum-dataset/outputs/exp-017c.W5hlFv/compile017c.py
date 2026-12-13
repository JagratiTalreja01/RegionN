"""Target reconstruction, E0 compilation, independent resource counting, and compact verification."""
from pathlib import Path
import json,sys,os,time,math
import numpy as np
from qiskit import QuantumCircuit,qpy
from qiskit.circuit import ParameterVector
from qiskit.circuit.library.standard_gates import get_standard_gate_name_mapping
from qiskit.transpiler import Target,InstructionProperties,QubitProperties
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

OUT=Path(__file__).resolve().parent
CFG=json.loads((OUT/'config.json').read_text())
PREV=OUT.parent/'exp-016b.85BIOC'
A2=OUT.parent/'exp-016a2.NiRu0e'
sys.path.insert(0,str(A2))
from direct016a2 import src,old,ref,theta,sha,rss,mem,save
from scipy.special import expit
from collections import Counter,deque

def dump(p,x):save(p,x)
def load(p):return json.loads(p.read_text())

def edges(n):
    rows={8:4,16:4,32:8,64:8,128:16,256:16}[n]
    cols=n//rows
    return ([(i*cols+j,i*cols+j+1) for i in range(rows) for j in range(cols-1)]
        +[(i*cols+j,(i+1)*cols+j) for i in range(rows-1) for j in range(cols)])

def parameterized(n):
    x=ParameterVector('feature',n)
    w=ParameterVector('theta',9*n)
    q=QuantumCircuit(n,n,name=f'E0_R{n}')
    for i in range(n):
        q.ry(x[i],i)
        q.rz(.5*x[i],i)
    for r in range(3):
        for s in range(n):
            i=(r*n+s)*3
            q.rx(w[i],s);q.ry(w[i+1],s);q.rz(w[i+2],s)
        for i,j in edges(n):
            q.cx(i,j)
    q.measure(range(n),range(n))
    return q

def prep_inputs():
    frozen=load(PREV/'frozen'/'inputs.json')
    assert sha(PREV/'frozen'/'inputs.json')==load(PREV/'frozen'/'inputs.sha256.json')['sha256']
    result={}
    for n in CFG['widths']:
        rows={}
        if n<=16:
            for f in (2,3,4):
                z=frozen['k64_archived'][f'{f}-{n}']
                rows[f'fold{f}']=dict(x=z['x'],t=theta(f,n).tolist(),patch_id=z['patch_id'],fold=f,
                          source_checkpoint_sha256=sha(ref.prod.root(f,n)/'step_1000.npz'))
        else:
            point=next(p for p in frozen['k256'] if p['N']==n and p['fold']==2)
            for key in ('initial','stress'):
                x=np.asarray(point['representative'][0],dtype=np.float32)
                if key=='stress':
                    x=np.clip(np.float32(1.5)*x,-3,3)
                rows[key]=dict(x=x.tolist(),t=frozen['parameters'][str(n)][key],patch_id=point['patch_ids'][0],source='EXP-016B synthetic regime')
        result[str(n)]=rows
        q=parameterized(n)
        counts=q.count_ops()
        assert counts['rx']==3*n and counts['ry']==4*n and counts['rz']==4*n
        assert counts['cx']==3*len(edges(n)) and counts['measure']==n and len(q.parameters)==10*n
        for key,data in rows.items():
            b=bind(q,data)
            if n<=16:
                assert b.remove_final_measurements(inplace=False)==src.circuit(n,np.asarray(data['x'],np.float32),np.asarray(data['t'],np.float32))
    dump(OUT/'frozen_inputs.json',result)

def bind(q,record):
    x=(np.float32(.25)*np.asarray(record['x'],np.float32)).astype(float)
    t=np.asarray(record['t'],np.float32).astype(float).ravel()
    value={'feature':x,'theta':t}
    assignments={}
    for p in q.parameters:
        name,idx=p.name.split('[')
        assignments[p]=float(value[name][int(idx[:-1])])
    return q.assign_parameters(assignments,inplace=False,strict=True)

def target_for(data):
    timing=data['timing']
    qs=[QubitProperties(t1=x['t1_s'],t2=x['t2_s'],frequency=x['frequency_hz']) for x in data['qubit_properties']]
    out=Target(num_qubits=data['qubits'],dt=data['dt_s'],qubit_properties=qs,
               concurrent_measurements=data.get('concurrent_measurements'),**timing)
    standard=get_standard_gate_name_mapping()
    skipped=[]
    for k,values in data['instructions'].items():
        op=standard.get(k)
        if op is None or op.num_qubits!=values['num_qubits']:
            skipped.append(k)
            continue
        support={}
        for p in values['properties']:
            q=tuple(p['qargs']) if p['qargs'] is not None else None
            support[q]=None if p['no_properties'] else InstructionProperties(duration=p['duration_s'],error=p['error'])
        out.add_instruction(op,support,name=k)
    assert all(t in out.operation_names for t in ('measure','rz','sx'))
    return out,skipped

def graph_layout(n,data):
    a=[set() for _ in range(data['qubits'])]
    for u,v in data['edges']:
        a[u].add(v);a[v].add(u)
    seed=min(range(len(a)),key=lambda i:(-len(a[i]),i))
    seq=[seed]
    visited={seed}
    waiting=deque([seed])
    while waiting and len(seq)<n:
        i=waiting.popleft()
        for v in sorted(a[i],key=lambda k:(-len(a[k]),k)):
            if v not in visited:
                seq.append(v);visited.add(v);waiting.append(v)
                if len(seq)==n:break
    if len(seq)<n:
        raise ValueError('The deterministic BFS component does not have enough qubits')
    i,j=np.array(edges(n)).T
    G=csr_matrix((np.ones(2*len(i)),(np.r_[i,j],np.r_[j,i])),shape=(n,n))
    order=reverse_cuthill_mckee(G,symmetric_mode=True)
    p=np.empty(n,dtype=int)
    p[order]=seq
    return p.tolist()

def operation_stats(values):
    known=[v for v in values if v is not None]
    return dict(total=len(values),covered=len(known),
                mean=float(np.mean(known)) if known else None,
                median=float(np.median(known)) if known else None,
                max=float(max(known)) if known else None,
                product_covered=math.prod(1-v for v in known) if known else None,
                product_complete=math.prod(1-v for v in known) if len(known)==len(values) else None)

def compute(q,target,data,n):
    counts=Counter()
    used=set()
    errors={'single':[],'entangling':[],'readout':[]}
    timeq=np.zeros(q.num_qubits,dtype=np.int64)
    dq=data['dt_s']; align=data['timing']
    missing_time=0;timed=0;virtual=0
    measurement={}
    supported=0; entdepth=[0]*q.num_qubits
    partial_last=0
    for item in q.data:
        op=item.operation
        ix=tuple(q.find_bit(w).index for w in item.qubits)
        key=op.name
        if key=='barrier':
            if ix:
                end=max(timeq[list(ix)])
                timeq[list(ix)]=end
            continue
        assert target.instruction_supported(key,ix),(key,ix)
        counts[key]+=1
        used.update(ix)
        supported+=1
        err=target[key].get(ix,target[key].get(None))
        duration=getattr(err,'duration',None)
        error=getattr(err,'error',None)
        if key=='measure':
            j=q.find_bit(item.clbits[0]).index
            assert j not in measurement
            measurement[j]=ix[0]
            errors['readout'].append(error)
        elif len(ix)==2:
            errors['entangling'].append(error)
            depth=max(entdepth[i] for i in ix)+1
            for i in ix:entdepth[i]=depth
        elif len(ix)==1 and key not in ('delay','reset'):
            errors['single'].append(error)
        if key=='rz' and duration==0:
            virtual+=1
        if duration is None or dq is None:
            missing_time+=1
            continue
        timed+=1
        a=align['acquire_alignment'] if key=='measure' else align['pulse_alignment']
        first=max(timeq[list(ix)])
        if duration!=0:
            first=((first+a-1)//a)*a
        stop=first+int(round(duration/dq))
        timeq[list(ix)]=stop
        partial_last=max(partial_last,stop)
    assert len(measurement)==n and len(set(measurement.values()))==n and set(measurement)==set(range(n))
    final=q.layout.final_index_layout(filter_ancillas=True)
    initial=q.layout.initial_index_layout(filter_ancillas=True)
    assert len(initial)==len(final)==n and all(measurement[i]==final[i] for i in range(n)),(measurement,final)
    assert counts==Counter({k:int(v) for k,v in q.count_ops().items() if k!='barrier'})
    oracle_depth=q.depth(lambda instr:len(instr.qubits)==2 and instr.operation.name!='barrier')
    assert max(entdepth)==oracle_depth
    er={category:operation_stats(v) for category,v in errors.items()}
    gate=[er[c]['product_complete'] for c in ('single','entangling')]
    read=er['readout']['product_complete']
    all_complete=all(v is not None for v in gate)
    duration=float(partial_last*dq) if dq is not None and not missing_time else None
    coherence={}
    for key in ('t1_s','t2_s'):
        v=[data['qubit_properties'][i][key] for i in used]
        good=[x for x in v if x is not None and x>0]
        coherence[key]=dict(covered=len(good),median=float(np.median(good)) if good else None,
                            minimum=min(good) if good else None,
                            duration_over_median=duration/np.median(good) if good and duration is not None else None)
    return dict(physical_used=len(used),physical_wires=q.num_qubits,active_physical_wires=sorted(used),initial_layout=initial,final_layout=final,
                measurement_map=[measurement[i] for i in range(n)],instruction_count_by_type=dict(counts),
                native_one=sum(len(v) for k,v in errors.items() if k=='single'),
                native_two=len(errors['entangling']),measurements=len(errors['readout']),physical_depth=q.depth(),
                two_qubit_depth=oracle_depth,native_two_over_logical_cx=len(errors['entangling'])/(3*len(edges(n))),
                verified_native_instructions=supported,virtual_zero_duration_rz=virtual,duration_s=duration,
                duration_known_operation_count=timed,duration_missing_operation_count=missing_time,
                gate_error_product=math.prod(gate) if all_complete else None,readout_error_product=read,
                combined_error_product=math.prod(gate)*read if all_complete and read is not None else None,
                errors=er,coherence=coherence,measurement_map_verified=True)

def compile(job,path):
    n=job['N']
    data=load(OUT/job['snapshot'])
    target,skip=target_for(data)
    q=parameterized(n)
    if job['branch']=='bound':
        q=bind(q,load(OUT/'frozen_inputs.json')[str(n)][job['case']])
    init=graph_layout(n,data) if job['layout']=='connected_rcm' else None
    pm=generate_preset_pass_manager(optimization_level=job['optimization'],target=target,
             seed_transpiler=job['seed'],initial_layout=init)
    counts=[]
    def callback(**value):
        name=type(value['pass_']).__name__
        if 'Swap' in name or 'SabreLayout' in name:
            counts.append(dict(pass_name=name,dag_swaps=int(value['dag'].count_ops().get('swap',0))))
    t=time.perf_counter()
    compiled=pm.run(q,callback=callback)
    runtime=time.perf_counter()-t
    record=compute(compiled,target,data,n)
    if job['branch']=='parameterized':
        cases=load(OUT/'frozen_inputs.json')[str(n)]
        assert len(compiled.parameters)==len(q.parameters)
        for case in cases.values():
            assert not bind(compiled,case).parameters
    else:
        assert not compiled.parameters
    dest=path/'transpiled.qpy'
    tmp=path/'transpiled.partial'
    with tmp.open('wb') as f:qpy.dump(compiled,f)
    tmp.replace(dest)
    dump(path/'worker.json',dict(**record,compile_s=runtime,peak_rss_kib=rss(),routing_observations=counts,
           reported_pre_decomposition_swap_count=max((d['dag_swaps'] for d in counts),default=None),
           excluded_nonstandard_instructions=skip,qpy_sha256=sha(dest)))

def numerical(job,path,cases):
    n=job['N']
    assert n in [8,16]
    with (path/'transpiled.qpy').open('rb') as f:
        compiled=qpy.load(f)[0]
    record=load(path/'worker.json')
    active=record['active_physical_wires']
    if len(active)>CFG['max_compact_statevector_wires']:
        return dict(status='numerical_width_guard',active_wires=len(active))
    lut={q:k for k,q in enumerate(active)}
    bybit=record['measurement_map']
    ri=np.arange(1<<len(active),dtype=np.int64)
    logical=np.zeros(len(ri),dtype=np.int64)
    for i,q in enumerate(bybit):
        logical|=((ri>>lut[q])&1)<<i
    source=load(OUT/'frozen_inputs.json')[str(n)]
    from qiskit_aer import AerSimulator
    sim=AerSimulator(method='statevector',device='CPU',max_parallel_threads=1)
    errors=[]
    for label in cases:
        info=source[label]
        q=bind(compiled,info)
        compact=QuantumCircuit(len(active))
        compact.global_phase=q.global_phase
        for instruction in q.data:
            if instruction.operation.name not in ('measure','barrier','delay'):
                compact.append(instruction.operation,[lut[q.find_bit(r).index] for r in instruction.qubits])
        compact.save_probabilities()
        result=sim.run(compact,shots=1,seed_simulator=7).result()
        assert result.success
        p=np.bincount(logical,weights=np.asarray(result.data()['probabilities']),minlength=1<<n)
        f=info['fold']
        dx=np.asarray(info['x'],np.float32)[None,:]
        t=np.asarray(info['t'],np.float32)
        dense=src.Dense(n)
        state=dense.evolve(dense.encode(dx)[0],t)[0][0]
        p0=state.real**2+state.imag**2
        obs=p@dense.signs
        obs0=p0@dense.signs
        clf,scaler=ref.joblib.load(ref.prod.root(f,n)/'M4.joblib')
        m=lambda z:float(clf.predict_proba(z[None,1:] if scaler is None else scaler.transform(z[None,1:]))[0,1])
        proposed,original=m(obs),m(obs0)
        threshold=load(ref.prod.root(f,n)/'thresholds.json')['M4']
        delta=float(abs(p-p0).max()); ob=float(abs(obs-obs0).max())
        tol=CFG['small_equivalence_tolerance']
        assert max(delta,ob,abs(proposed-original),abs(p.sum()-1))<=tol
        errors.append(dict(case=label,patch_id=info['patch_id'],max_basis_probability_error=delta,max_observable_error=ob,
                           readout_error=abs(proposed-original),strict_decision_equal=bool((proposed>=threshold)==(original>=threshold)),
                           reference_boundary=bool(abs(original-threshold)<=CFG['probability_boundary'])))
    return dict(status='verified',active_wires=len(active),cases=errors,peak_rss_kib=rss())

if __name__=='__main__':
    cmd=sys.argv[1]
    if cmd=='compile':
        compile(json.loads(sys.argv[2]),Path(sys.argv[3]))
    elif cmd=='numeric':
        path=Path(sys.argv[3])
        dump(path/'numerical_worker.json',numerical(json.loads(sys.argv[2]),path,json.loads(sys.argv[4])))
