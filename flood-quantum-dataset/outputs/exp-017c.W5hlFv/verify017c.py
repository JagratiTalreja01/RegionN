"""Independently derive all native counts, calibration products, and ASAP timings."""
from compile017c import *
from qiskit.transpiler import PassManager
from qiskit.transpiler.passes import ASAPScheduleAnalysis,ConstrainedReschedule
from qiskit.converters import circuit_to_dag
from functools import lru_cache
import pandas as pd

@lru_cache(maxsize=None)
def lookup(path):
    data=load(OUT/path)
    target,_=target_for(data)
    return data,target

def count_and_depth(q,frontier):
    state={bit:0 for bit in (*q.qubits,*q.clbits)}
    for item in q.data:
        bits=item.qubits+item.clbits
        rank=max((state[x] for x in bits),default=0)+int(frontier(item))
        for bit in bits:
            state[bit]=rank
    return max(state.values())

def run():
    records=load(OUT/'compile_results.json')
    logical=[]
    for n in CFG['widths']:
        q=parameterized(n)
        e=len(edges(n))
        rows={8:4,16:4,32:8,64:8,128:16,256:16}[n]
        assert e==2*n-rows-n//rows
        m=q.count_ops()
        assert 11*n==m['rz']+m['ry']+m['rx'] and m['cx']==3*e and m['measure']==n
        depth=count_and_depth(q,lambda x:x.operation.name!='barrier')
        assert depth==q.depth()
        logical.append(dict(N=n,grid_rows=rows,grid_columns=n//rows,edges=e,input_parameters=n,
                     trainable_parameters=9*n,rotation_gates=11*n,logical_CNOT=3*e,
                     gates_before_measurement=11*n+3*e,measurement_ops=n,
                     logical_depth_including_measurement=depth,two_qubit_depth=q.depth(lambda x:len(x.qubits)==2),
                     measurement_bases=1))
    pd.DataFrame(logical).to_csv(OUT/'logical_resources.csv',index=False)
    checks=[]
    for r in records:
        if r['status']!='success':
            continue
        p=OUT/'tasks'/r['task']
        assert sha(p/'transpiled.qpy')==r['qpy_sha256']
        snapshot,tgt=lookup(r['snapshot'])
        with (p/'transpiled.qpy').open('rb') as qfile:q=qpy.load(qfile)[0]
        dag=circuit_to_dag(q)
        assert r['physical_depth']==dag.depth()
        assert r['two_qubit_depth']==count_and_depth(q,lambda x:len(x.qubits)==2 and x.operation.name!='barrier')
        assert r['instruction_count_by_type']=={k:v for k,v in dag.count_ops().items() if k!='barrier'}
        count=[0,0,0]
        errors=[[],[],[]]
        mapping={}
        touched=set()
        lookup_ops={k:{tuple(v['qargs']) if v['qargs'] is not None else None:v for v in d['properties']}
                    for k,d in snapshot['instructions'].items()}
        qindex={bit:i for i,bit in enumerate(q.qubits)}
        cindex={bit:i for i,bit in enumerate(q.clbits)}
        for node in dag.op_nodes():
            op=node.op.name
            if op=='barrier':continue
            ix=tuple(qindex[x] for x in node.qargs)
            touched.update(ix)
            if op=='measure':
                k=2
                mapping[cindex[node.cargs[0]]]=ix[0]
            elif len(ix)==2:k=1
            elif len(ix)==1 and op not in ('reset','delay'):k=0
            else:continue
            count[k]+=1
            v=lookup_ops[op].get(ix,lookup_ops[op].get(None))
            assert v is not None
            errors[k].append(v['error'])
        assert count==[r['native_one'],r['native_two'],r['measurements']]
        assert r['physical_used']==len(touched) and r['physical_wires']==q.num_qubits
        assert r['measurement_map']==[mapping[i] for i in range(r['N'])]
        assert abs(r['native_two_over_logical_cx']-count[1]/(3*len(edges(r['N']))))<1e-14
        products=[]
        for category,items in zip(('single','entangling','readout'),errors):
            valid=[v for v in items if v is not None]
            rec=r['errors'][category]
            assert rec['covered']==len(valid) and rec['total']==len(items)
            if len(valid)==len(items):
                value=float(np.exp(np.log1p(-np.asarray(valid)).sum()))
                assert abs(value-rec['product_complete'])<1e-13
                products.append(value)
            else:
                assert rec['product_complete'] is None
        proxy_residual=None
        if len(products)==3:
            proxy_residual=abs(math.prod(products)-r['combined_error_product'])
            assert proxy_residual<1e-13
        difference=None
        if r['duration_s'] is not None:
            d=tgt.durations()
            pm=PassManager([ASAPScheduleAnalysis(durations=d,target=tgt),ConstrainedReschedule(target=tgt)])
            pm.run(q)
            end=max(t0+d.get(node.op.name,[qindex[b] for b in node.qargs],unit='dt')
                    for node,t0 in pm.property_set['node_start_time'].items() if node.op.name!='barrier')
            difference=abs(end*tgt.dt-r['duration_s'])
            assert difference<tgt.dt/10,(r['task'],difference)
        checks.append(dict(task=r['task'],N=r['N'],backend=r['backend'],counts_layout_connectivity_checked=True,
                           scheduled_duration_residual_s=difference,error_proxy_residual=proxy_residual))
    pd.DataFrame(checks).to_csv(OUT/'independent_resource_audit.csv',index=False)
    dump(OUT/'independent_resource_audit.json',dict(success_records=len(checks),
        duration_checks=sum(r['scheduled_duration_residual_s'] is not None for r in checks),
        max_scheduled_duration_residual_s=max((r['scheduled_duration_residual_s'] for r in checks if r['scheduled_duration_residual_s'] is not None),default=None),
        max_error_proxy_residual=max((r['error_proxy_residual'] for r in checks if r['error_proxy_residual'] is not None),default=None),
        logical_widths=CFG['widths']))

if __name__=='__main__':run()
