from pathlib import Path
from collections import Counter
from itertools import product
from functools import lru_cache
from math import ceil,log2,log,exp,comb,fsum
import json,csv,time,hashlib,ast,resource
import numpy as np
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator
from qiskit.synthesis import gridsynth_rz
from qiskit.circuit import ParameterVector

O=Path(__file__).resolve().parent
C=O.parent/'exp-017c.W5hlFv'
A=O.parent/'exp-019a.nUtpCK'
S=O.parent/'exp-017a2.5lE7gv'
F=O.parent/'exp-015c.3rcpvC'
D=json.loads((O/'design.json').read_text())
START=time.monotonic();RAM=[]
def headroom():
    m={k:int(v.split()[0]) for k,v in (line.split(':',1) for line in Path('/proc/meminfo').read_text().splitlines())}
    RAM.append(m['MemAvailable']/m['MemTotal'])
    assert RAM[-1]>=.25 and time.monotonic()-START<3600
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
@lru_cache(None)
def hashes(d):
    return dict((r.split(maxsplit=1)[1].strip().removeprefix('./'),r.split()[0]) for r in (d/'SHA256SUMS').read_text().splitlines())
def verified(p):
    assert sha(p)==hashes(p.parent)[p.name]
    return p
def write(n,rows):
    p=O/n;t=p.with_suffix(p.suffix+'.partial')
    assert not p.exists()
    with t.open('x') as f:
        if p.suffix=='.csv':
            w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
        else:json.dump(rows,f,indent=2,allow_nan=False)
    t.replace(p)
def csvrows(p):
    return list(csv.DictReader(verified(p).open()))
def legacy_circuit_functions():
    # Execute only the two audited, pure circuit definitions, never the producer.
    src=ast.parse(verified(C/'compile017c.py').read_text())
    code=ast.Module(body=[n for n in src.body if isinstance(n,ast.FunctionDef) and n.name in ('edges','parameterized','bind')],type_ignores=[])
    ns=dict(QuantumCircuit=QuantumCircuit,ParameterVector=ParameterVector,np=np)
    exec(compile(code,str(C/'compile017c.py'),'exec'),ns)
    return ns
def depth(q,weight):
    last=[0]*q.num_qubits
    for g in q.data:
        ix=[q.find_bit(b).index for b in g.qubits]
        step=max(last[i] for i in ix)+weight(g.operation.name)
        for i in ix:last[i]=step
    return max(last)
def independent_edges(r,c):
    return {(i,j) for i in range(r*c) for j in range(i+1,r*c)
            if abs(i//c-j//c)+abs(i%c-j%c)==1}
def logical():
    ns=legacy_circuit_functions()
    archived={int(r['N']):r for r in csvrows(C/'logical_resources.csv')}
    rows=[];circuits={}
    for nn,(r,c) in D['grid'].items():
        n=int(nn);q=ns['parameterized'](n);circuits[n]=q
        e=independent_edges(r,c)
        tags=Counter(q.count_ops())
        assert len(e)==2*n-r-c and set(ns['edges'](n))==e
        cx=[tuple(q.find_bit(b).index for b in z.qubits) for z in q.data if z.operation.name=='cx']
        assert Counter(cx)==Counter({a:3 for a in e})
        assert tags=={'rx':3*n,'ry':4*n,'rz':4*n,'cx':3*len(e),'measure':n}
        assert len(q.parameters)==10*n
        assert depth(q,lambda _:1)==q.depth()==int(archived[n]['logical_depth_including_measurement'])
        g=11*n+3*len(e); assert g==int(archived[n]['gates_before_measurement'])
        rows.append(dict(N=n,rows=r,columns=c,edges=len(e),encode=2*n,trained_rotations=9*n,rotations=11*n,cx=3*len(e),
            unitary_gates=g,quantum_angles=9*n,m4_head=n+len(e)+1,m4_total=10*n+len(e)+1,h8_head=2*n+len(e)+1,
            h8_total=11*n+len(e)+1,observables=n+len(e),bases=1,depth_unitary=depth(q,lambda name:name!='measure'),
            depth_measured=q.depth(),cx_depth=int(archived[n]['two_qubit_depth']),dense_complex128_bytes=16*2**n,
            architecture_status='trained folds archived' if n<=16 else 'structural only'))
    write('logical.csv',rows)
    return rows,circuits,ns

def exactly_synth(q,n,eps,fold):
    rotations=11*n
    out=QuantumCircuit(n,n)
    logs=[]
    for k,g in enumerate(q.data):
        name=g.operation.name
        wires=[q.find_bit(b).index for b in g.qubits]
        if name=='measure':
            out.measure(wires[0],q.find_bit(g.clbits[0]).index)
            continue
        if name=='cx':
            out.cx(*wires)
            continue
        theta=float(g.operation.params[0])
        piece=QuantumCircuit(1)
        if name=='ry':piece.sdg(0)
        if name in ('rx','ry'):piece.h(0)
        piece.compose(gridsynth_rz(theta,eps/rotations),inplace=True)
        if name in ('rx','ry'):piece.h(0)
        if name=='ry':piece.s(0)
        a=Operator(g.operation).data
        b=Operator(piece).data
        phase=np.trace(a.conj().T@b)
        b=b*np.conj(phase)/abs(phase)
        err=float(np.linalg.norm(a-b,ord=2))
        assert err<=eps/rotations+1e-13, (name,theta,err)
        cnt=piece.count_ops()
        assert set(cnt)<=set('h s sdg t tdg x y z id'.split())
        tc=cnt.get('t',0)+cnt.get('tdg',0)
        logs.append(dict(N=n,fold=fold,circuit_epsilon=eps,index=k,axis=name,angle=theta,T=tc,
                         Clifford=sum(cnt.values())-tc,phase_aligned_operator_error=err))
        out.compose(piece,wires,inplace=True)
    return logs,out

def synthesize(struct,circs,ns):
    records=json.loads(verified(C/'frozen_inputs.json').read_text())
    stats=[];angles=[];projection=[]
    for d in struct:
        n=d['N']; q=circs[n];m=d['rotations']
        for eps in D['synthesis_error']:
            headroom()
            t=ceil(3*log2(m/eps))
            assert abs(m*(eps/m)-eps)<1e-14
            # MA normal form: <=2 Clifford syllable gates per T plus one
            # terminal Clifford (one abstract primitive). Basis wrappers <=4.
            local=2*t+1
            cz=d['cx']
            c=m*local+2*(3*n)+4*(4*n)+cz
            lo=ceil(m*t/n)
            td=depth(q,lambda g:t if g in ('rx','ry','rz') else 0)
            projection.append(dict(N=n,circuit_epsilon=eps,rotations=m,per_rotation_eps=eps/m,
                T_per_rotation=t,T_count=m*t,Clifford_budget_abstract=c,CX=cz,T_depth_capacity_lower=lo,
                T_depth_uniform_dependency_schedule=td,T_depth_serial=m*t,
                approximate_status='leading-log scenario, not bounds on actual synthesis'))
            if n<=16:
                for fold in ('fold2','fold3','fold4'):
                    headroom()
                    bound=ns['bind'](q,records[str(n)][fold])
                    batch,out=exactly_synth(bound,n,eps,fold)
                    angles.extend(batch)
                    ops=out.count_ops()
                    T=sum(ops.get(x,0) for x in ('t','tdg'))
                    cct=sum(ops.values())-T-n
                    theoretical=fsum(x['phase_aligned_operator_error'] for x in batch)
                    assert theoretical<=eps and T==sum(x['T'] for x in batch) and cct==cz+sum(x['Clifford'] for x in batch)
                    stats.append(dict(N=n,fold=fold,circuit_epsilon=eps,rotations=m,T_count=T,Clifford_count=cct,
                                      T_depth_dependency=depth(out,lambda g:g in ('t','tdg')),
                                      Clifford_T_gate_depth_including_measurement=out.depth(),operator_error_triangle_upper=theoretical,
                                      max_rotation_operator_error=max(x['phase_aligned_operator_error'] for x in batch)))
    write('synthesis-estimates.csv',projection)
    write('synthesis-audited.csv',stats)
    write('rotation-audit.csv',angles)
    return projection

def reed_muller():
    good=[0]*16;bad=[0]*16
    for x in range(1<<15):
        weight=0;syndrome=0
        for i in range(15):
            if x>>i&1:
                weight+=1;syndrome^=i+1
        if syndrome==0:(bad if weight%2 else good)[weight]+=1
    assert bad[:4]==[0,0,0,35] and sum(good)+sum(bad)==2048
    return good,bad
GOOD,BAD=reed_muller()
def distill(e):
    good=fsum(k*e**i*(1-e)**(15-i) for i,k in enumerate(GOOD))
    bad=fsum(k*e**i*(1-e)**(15-i) for i,k in enumerate(BAD))
    return good+bad,bad/(good+bad)
def magic(raw,budget,T):
    vals=[];err=raw
    for r in range(2):
        acc,err=distill(err)
        vals.append(acc)
        if err*T<=budget:
            # Per delivered state: final round retries renew all 15 inputs.
            expected_attempts=1/acc if r==0 else (1+15/vals[0])/acc
            raw_count=15/acc if r==0 else 225/(vals[0]*acc)
            return r+1,err,vals,expected_attempts,raw_count
    return None
def logical_error(p,d):
    return .1*(100*p)**((d+1)//2)
def scenario(n,syn,beta,p,raw,lanes,executions=1):
    T=syn['T_count'];c=syn['Clifford_budget_abstract'];target=beta/executions
    rr=magic(raw,target/4,T)
    if rr is None:return dict(status='unavailable within two ideal factory rounds')
    rounds,e,accept,attempts,rawdemand=rr
    buffer=1 if rounds==1 else 16
    # Serialized consumer, ideal supply distributed across lanes with a batch
    # of ceil(T/F) output-equivalents on each. Mean service, no queue bound.
    for d in range(3,102,2):
        pf=logical_error(p,d)
        compute=d*(2+3*(T+c))
        rounds_per_lane=ceil(T/lanes)
        service=rounds_per_lane*attempts*11*d
        cycles=compute+service
        v_data=(n+1)*cycles
        v_factory=T*attempts*11*d*(11+buffer)
        if pf*v_data<=target/2 and pf*v_factory<=target/4:break
    else:return dict(status='unavailable in distance search')
    count=n*(2*d*d-1)
    factory=lanes*(11+buffer)*2*d*d
    return dict(status='conditional',distance=d,logical_data_patches=n,illustrative_surgery_patches=1,
       data_only_physical_qubits=count,surgery_patch_qubits=2*d*d-1,
       factory_active_tiles_per_lane=11,factory_buffer_tiles_per_lane=buffer,factory_and_buffer_qubits=factory,
       modeled_component_qubits=count+2*d*d-1+factory,
       factory_attempt_cycles=11*d,compute_cycles=compute,mean_magic_service_cycles=service,
       serial_plus_supply_cycle_proxy=cycles,isolated_magic_throughput_per_cycle=lanes/(attempts*11*d),
       data_patch_cycles=v_data,factory_patch_cycles=v_factory,logical_rate_per_patch_cycle=pf,
       required_max_patch_cycle_rate=min(target/(2*v_data),target/(4*v_factory)),
       data_failure_proxy=pf*v_data,factory_failure_proxy=pf*v_factory,intrinsic_magic_failure_proxy=T*e,
       union_per_execution_proxy=pf*(v_data+v_factory)+T*e,whole_workload_bound_proxy=min(1,executions*(pf*(v_data+v_factory)+T*e)),
       factory_rounds=rounds,magic_out_error=e,acceptance_round_1=accept[0],acceptance_round_2=accept[1] if len(accept)>1 else '',
       expected_factory_attempts_per_T=attempts,raw_injections_per_T=rawdemand,
       hard_end_to_end_runtime='unavailable; no routing, physical schedule or supply-tail bound')
def rectangular(rows):
    keys=dict.fromkeys(k for r in rows for k in r)
    return [{k:r.get(k,'') for k in keys} for r in rows]
def sweeps(struct,synth):
    resources=[];runtime=[];infer=[];strict=[];train=[]
    n_by={r['N']:r for r in struct}
    for s,p,b,raw,F0 in product(synth,D['physical_error'],D['logical_failure'],D['raw_magic_error'],D['factories']):
        n=s['N']
        result=scenario(n,s,b,p,raw,F0)
        base=dict(N=n,synthesis_epsilon=s['circuit_epsilon'],T_count=s['T_count'],p_phys=p,failure_budget=b,raw_magic_error=raw,lanes=F0)
        resources.append(base|result)
        if result['status']=='conditional':
            for t in D['cycle_us']:
                sec=result['serial_plus_supply_cycle_proxy']*t*1e-6
                runtime.append(base|dict(distance=result['distance'],cycle_us=t,compute_s=result['compute_cycles']*t*1e-6,
                    mean_factory_supply_s=result['mean_magic_service_cycles']*t*1e-6,latency_s_proxy=sec,
                    serial_throughput_executions_per_s=1/sec,
                    factory_magic_states_per_s=result['isolated_magic_throughput_per_cycle']/(t*1e-6),
                    component_qubit_seconds_proxy=result['modeled_component_qubits']*sec))
    # Anchor workload cases vary shot count and number of inputs, while the
    # detailed full sweep above retains all 3 error/precision/cycle settings.
    for s in [r for r in synth if r['circuit_epsilon']==.001]:
        n=s['N'];r=n_by[n]
        anchor=dict(N=n,synthesis_epsilon=.001,p_phys=.001,failure_budget=.001,raw_magic_error=.001,cycle_us=1)
        for F0 in D['factories']:
            m=scenario(n,s,.001,.001,.001,F0)
            assert m['status']=='conditional'
            t=m['serial_plus_supply_cycle_proxy']*1e-6
            for P,S0 in product(D['workload_patches'],D['shots']):
                W=P*S0
                infer.append(anchor|dict(lanes=F0,patches=P,shots_per_patch=S0,executions=W,unitary_ops=W*r['unitary_gates'],
                     compiled_Clifford_T_ops_proxy=W*(s['T_count']+s['Clifford_budget_abstract']),
                     magic_states=W*s['T_count'],expected_raw_injections=W*s['T_count']*m['raw_injections_per_T'],
                     per_patch_serial_s_proxy=S0*t,patches_per_hour_serial_proxy=3600/(S0*t),total_serial_hours_proxy=W*t/3600,
                     component_qubit_hours_proxy=W*t*m['modeled_component_qubits']/3600,
                     expected_faulty_shots_upper=W*m['union_per_execution_proxy'],
                     any_failure_union_upper=min(1,W*m['union_per_execution_proxy'])))
                if F0==1:
                    rr=scenario(n,s,.001,.001,.001,F0,executions=W)
                    strict.append(anchor|dict(patches=P,shots_per_patch=S0,executions=W,target_per_execution=.001/W)|rr)
            for S0 in D['shots']:
                w=512000*S0
                train.append(anchor|dict(lanes=F0,shots_per_objective_input=S0,optimizer_input_states=512000,shot_executions=w,
                    extra_archive_input_states=9600 if n<=16 else '',
                    T_demand=w*s['T_count'],conditional_training_days=w*t/86400,
                    additional_archive_context='1536 monitor +64 mechanism +6000 train/cal +2000 eval; excludes recovery checks' if n<=16 else 'hypothetical scaling; no training'))
    write('surface-code-and-factory.csv',rectangular(resources))
    write('runtime.csv',runtime)
    write('inference-workloads.csv',infer)
    write('strict-workload-budget.csv',rectangular(strict))
    write('SPSA-workloads.csv',train)
    write('factory-enumerator.json',dict(accepted_even=GOOD,accepted_odd=BAD,
          input_scenarios=[dict(raw=x,acceptance=distill(x)[0],ideal_output=distill(x)[1]) for x in D['raw_magic_error']]))
if __name__=='__main__':
    headroom()
    l,c,ns=logical()
    s=synthesize(l,c,ns)
    sweeps(l,s)
    headroom()
    write('runtime-local.json',dict(seconds=time.monotonic()-START,minimum_sampled_available_RAM=min(RAM),
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
