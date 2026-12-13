from estimate import *
from decimal import Decimal,getcontext
from scipy.special import logit
import pandas as pd

V=O.parent/'exp-017a.2o6stK'
def table(name):
    return pd.read_csv(O/f'{name}.csv')
def verify():
    raw=table('surface-code-and-factory')
    inp=table('inference-workloads')
    src=table('synthesis-estimates')
    strict=table('strict-workload-budget')
    logical=table('logical')
    grid=logical.set_index('N')
    for r in inp.itertuples():
        assert r.executions==r.patches*r.shots_per_patch
        assert r.unitary_ops==grid.loc[r.N,'unitary_gates']*r.executions
        assert int(r.magic_states)==int(src.query('N==@r.N and circuit_epsilon==.001').T_count.iloc[0])*r.executions
        assert abs(r.total_serial_hours_proxy-r.per_patch_serial_s_proxy*r.patches/3600)<1e-8
    getcontext().prec=100
    def independent_magic(e):
        z=1-2*e
        a=(1+15*z**8)/16
        signed=(z**15+15*z**7)/16
        return a,(a-signed)/(2*a)
    for r in list(raw.itertuples())+list(strict.itertuples()):
        threshold=r.failure_budget/(r.executions if hasattr(r,'executions') else 1)
        tc=int(src.query("N==@r.N and circuit_epsilon==@r.synthesis_epsilon").T_count.iloc[0])
        e=Decimal(str(r.raw_magic_error))
        history=[]
        for k in range(2):
            a,e=independent_magic(e);history.append((a,e))
            if float(e)*tc<=threshold/4:break
        if r.status!='conditional':
            assert float(e)*tc>threshold/4
            continue
        assert r.factory_rounds==k+1 and abs(float(e)-r.magic_out_error)<=max(1e-35,float(e)*1e-10)
        assert abs(float(history[0][0])-r.acceptance_round_1)<1e-12
        d=int(r.distance);duration=r.serial_plus_supply_cycle_proxy
        limit=min(threshold/2/r.data_patch_cycles,threshold/4/r.factory_patch_cycles)
        assert d%2==1 and d>=3
        assert r.data_only_physical_qubits==r.N*(2*d*d-1)
        assert r.logical_rate_per_patch_cycle<=limit*(1+1e-12)
        assert r.union_per_execution_proxy<=threshold*(1+1e-12)
        if d>3:
            prev=d-2
            scaled=min(threshold/2/(r.data_patch_cycles*prev/d),threshold/4/(r.factory_patch_cycles*prev/d))
            assert .1*(100*r.p_phys)**((prev+1)/2)>scaled
        assert abs((r.compute_cycles+r.mean_magic_service_cycles)/duration-1)<1e-12
    for _,a in raw.query("status=='conditional'").groupby(['N','synthesis_epsilon','p_phys','raw_magic_error','lanes']):
        assert all(np.diff(a.sort_values('failure_budget',ascending=False).distance)>=0)
    for _,a in raw.query("status=='conditional'").groupby(['N','synthesis_epsilon','failure_budget','raw_magic_error','lanes']):
        assert all(np.diff(a.sort_values('p_phys').distance)>=0)
    for _,a in src.groupby('N'):
        order=a.sort_values('circuit_epsilon',ascending=False)
        assert all(np.diff(order.T_count)>=0) and all(np.diff(order.per_rotation_eps)<=0)
    err=table('rotation-audit')
    cir=table('synthesis-audited')
    for r in cir.itertuples():
        e=err.query('N==@r.N and fold==@r.fold and circuit_epsilon==@r.circuit_epsilon')
        assert len(e)==11*r.N and abs(e.phase_aligned_operator_error.sum()-r.operator_error_triangle_upper)<1e-13
        assert int(e['T'].sum())==r.T_count
        assert ceil(r.T_count/r.N)<=r.T_depth_dependency<=r.T_count
    assert (2**8*16)==4096
    assert (512000==2*1000*256)
    write('independent-verification.json',dict(surface_and_strict_rows=len(raw)+len(strict),
        workload_rows=len(inp),audited_circuits=len(cir),audited_rotations=len(err),independent_magic_method='syndrome character sum, Decimal precision 100',
        code_distance_minimality=True,monotonicity='checked precision T planning counts, failure and physical error odd distances',
        irrelevant_missing_quantities='routed schedule, packaging/controller/injection footprint, actual hardware wall clock'))

def measurement():
    rows=[]
    for r in table('logical').itertuples():
        for eta,delta in product((.01,.02,.05),(.05,.01)):
            S0=ceil(2*log(2*r.observables/delta)/eta**2)
            assert 2*r.observables*exp(-S0*eta**2/2)<=delta
            assert 2*r.observables*exp(-(S0-1)*eta**2/2)>delta
            rows.append(dict(N=r.N,observables=r.observables,abs_error=eta,failure=delta,shots_bound=S0))
    write('simultaneous-measurement.csv',rows)
    co=pd.read_csv(verified(S/'coefficients.csv'))
    assert np.allclose(co.coefficient_fitted/co.fitted_scale,co.effective_coefficient)
    co=co[co.model.isin(('M4','std-H8')) & co.group.isin(('Z','ZZ')) & co.role.eq('train')]
    var=pd.read_csv(verified(S/'logit_variance_8192.csv'))
    margin=pd.read_csv(verified(S/'relative_margin_summary.csv'))
    q=var.query("model in ['M4','std-H8']")
    assert np.allclose(q.theory_full,q.theory_z+q.theory_zz+q.theory_cross)
    rows=[]
    for (n,model,event),w in co.groupby(['N','model','event']):
        base=q.query('N==@n and model==@model').iloc[0]
        L1=np.abs(w.effective_coefficient).sum()
        # Fixed example logit margins and tolerated probability perturbations.
        for m in [.1,.25,1.]:
            rows.append(dict(N=n,model=model,event=event,quantum_observables=len(w),quantum_coefficient_L1=L1,
               quantum_coefficient_L2=np.linalg.norm(w.effective_coefficient),logit_abs_error=m,worst_case_prob_error_cap=m/4,
               direct_Hoeffding_95_shots=ceil(2*L1**2*log(40)/m**2),
               empirical_pooled_theory_variance_8192=base.theory_full,empirical_variance_8192=base.empirical_full,
               cov_full_over_diag_8192=base.covariance_factor))
    write('frozen-logit-measurement.csv',rows)
    selected=margin.query("model in ['M4','std-H8'] and shots in [1024,4096,8192]")
    write('archived-margin-sensitivity.csv',selected.to_dict('records'))
    # A check from archived control-independent hardware pilot ideal probabilities.
    m=json.loads(verified(O.parent/'exp-018a2.5EMcnS'/'pilot_manifest.json').read_text())
    grid=independent_edges(4,2);pairs=sorted(grid,key=lambda z:(z[1]-z[0]!=1,z[0]))
    parity=np.array([[(-1)**((k&x).bit_count()) for x in [1<<i for i in range(8)]+[(1<<i)|(1<<j) for i,j in pairs]] for k in range(256)])
    checks=[]
    for r in m['circuits'][2:]:
        p=np.array(r['probabilities']);mu=p@parity
        cov=parity.T@(parity*p[:,None])-np.outer(mu,mu)
        np.testing.assert_allclose(cov/4096,r['covariance_4096'],atol=2e-15)
        np.testing.assert_allclose(np.diag(cov),1-mu**2,atol=2e-14)
        checks.append(dict(circuit=r['circuit'],probability=r['M4_probability'],threshold=r['threshold'],
             ideal_logit_margin=abs(logit(r['M4_probability'])-logit(r['threshold'])),min_cov_eigenvalue=np.linalg.eigvalsh(cov).min()))
    write('covariance-verification.csv',checks)

def compare():
    p=pd.read_csv(verified(A/'primary-macro.csv')).set_index('model')
    timing=pd.read_csv(verified(A/'K64-three-fold-archived-timing.csv'))
    config=json.loads(verified(A/'archived-classical-configurations.json').read_text())
    c4=[r for r in config if r['model']=='C4']
    m4={'C6':(91,'9 hidden tanh units','O(9N)'), 'C4':(None,'RBF distances; Platt probability','O(N × number of support vectors)'),
        'A-M2':(18,'regional trigonometric basis and two-parameter head','O(N)'), 'T2':(115,'3N+9E deterministic features','O(N+E)'),
        'E0-M4':(91,'state preparation, 8 Z + 10 ZZ','O(S(N+E)) classical extraction plus S quantum executions'),
        'std-H8':(99,'same E0 circuit plus X, train-only head scaler','same S quantum executions plus O(S(N+E)) extraction')}
    rows=[]
    for model,(n,d,k) in m4.items():
        r=p.loc[model]
        name={'E0-M4':'M4 end-to-end','std-H8':'std-H8 end-to-end'}.get(model,model)
        t=timing.query('N==8 and path==@name').iloc[0]
        rows.append(dict(model=model,ROC_AUC=r.roc_auc,PR_AUC=r.pr_auc,F1=r.f1,log_loss=r.log_loss,Region8_params=n,
                       params_min=n if n is not None else min(x['parameters'] for x in c4),
                       params_max=n if n is not None else max(x['parameters'] for x in c4),
                       support_min=min(x['support_vectors'] for x in c4) if model=='C4' else '',
                       support_max=max(x['support_vectors'] for x in c4) if model=='C4' else '',
                       representation=d,inference=k,archived_K64_CPU_256_ms=1000*t['median'],
                       CPU_256_IQR_ms=f'{1000*t.q25:.6g}–{1000*t.q75:.6g}',
                       cohort='predictivity EXP-019A nine-fold Region8; timing EXP-015C K64 same-input paths; distinct cohorts'))
    write('matched-comparators.csv',rows)
    src=verified(A/'regional-scaling.csv')
    (O/'archived-classical-scaling.csv').write_bytes(src.read_bytes())

def cones():
    ns=legacy_circuit_functions()
    rows=[]
    for n in map(int,D['grid']):
        q=ns['parameterized'](n)
        for sites in [(i,) for i in range(n)]+ns['edges'](n):
            support=set(sites)
            for g in reversed(q.data):
                if g.operation.name=='cx':
                    wires={q.find_bit(b).index for b in g.qubits}
                    if support&wires:support|=wires
            rows.append(dict(N=n,mask=';'.join(map(str,sites)),observable='Z' if len(sites)==1 else 'ZZ',causal_support_upper=len(support)))
    write('geometric-causal-cones.csv',rows)
if __name__=='__main__':
    headroom()
    verify()
    measurement()
    compare()
    cones()
    headroom()
    write('analysis-runtime.json',dict(seconds=time.monotonic()-START,minimum_available_RAM=min(RAM)))
