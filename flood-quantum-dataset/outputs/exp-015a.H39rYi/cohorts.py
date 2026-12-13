"""Build cohort manifests, archived-retention records, and training-fitted scales."""
from run015 import *
from qiskit import QuantumCircuit
import math
K=[a*b for a,b in GRIDS]
KEYS=['patch_id','scene_id','event_id','geography','catalog_s1_datetime','historical_split','corrected_label']
BASE=LABEL[KEYS].copy()
def read(n,key):return np.load(OUT/f'R{n}_{key}.npy',mmap_mode='r')
def hashes(v):return hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()

def scale_resources():
    gridrows=[];edgerows=[];resources=[]
    for a,b in GRIDS:
        n=a*b;G=rn.edges(a,b);E=2*n-a-b
        assert len(G)==E
        graph=QuantumCircuit(n)
        for i in range(n):graph.ry(0,i);graph.rz(0,i)
        for _ in range(3):
            for i in range(n):graph.rx(0,i);graph.ry(0,i);graph.rz(0,i)
            for i,j in G:graph.cx(i,j)
        assert graph.size()==11*n+3*E and graph.count_ops()['cx']==3*E
        gridrows.append(dict(N=n,rows=a,columns=b,cell_rows=32//a,cell_cols=32//b,pixels=1024//n,minimum_paired=512//n,edges=E))
        for k,(i,j) in enumerate(G):edgerows.append(dict(N=n,order=k,source=i,target=j,orientation='horizontal' if j-i==1 else 'vertical'))
        resources.append(dict(N=n,E=E,A_M2=2*n+2,A_M4=3*n+E+1,T1=3*n+1,T2=3*n+9*E+1,E0_M4=10*n+E+1,
                              H7_H8=11*n+E+1,qubits=n,encoding=2*n,variational=9*n,CNOT=3*E,logical=11*n+3*E,
                              depth=graph.depth(),angles=9*n,measurement_settings=1,
                              complex64_bytes=str(8*2**n),complex128_bytes=str(16*2**n),
                              complex64_batch256_bytes=str(256*8*2**n),complex128_batch256_bytes=str(256*16*2**n)))
    assert [resources[0][k] for k in ('A_M2','A_M4','T1','T2','E0_M4','H7_H8')]==[18,35,25,115,91,99]
    write('grids',gridrows);write('edges',edgerows);write('analytical_resources',resources)

def native():
    summary=[];ret=[];failed=[];elig={}
    for n in K:
        counts=read(n,'count');ok=read(n,'eligibility');elig[n]=ok
        o=counts[:,0]<512//n;s=counts[:,1]<512//n
        opt=o.any(1);sar=s.any(1)
        reason=np.select([opt&sar,opt,sar,~ok],['both','optical_only','sar_only','nonfinite_feature'],default='eligible')
        frame=LABEL[KEYS+['valid_annotation_fraction','water_fraction']].copy()
        frame['array_row']=np.arange(len(frame))
        frame['eligible']=ok;frame['exclusion_reason']=reason
        frame['min_optical']=counts[:,0].min(1)/(1024//n);frame['min_sar']=counts[:,1].min(1)/(1024//n)
        frame['failed_optical_regions']=o.sum(1);frame['failed_sar_regions']=s.sum(1);frame['failed_regions']=(o|s).sum(1)
        frame.to_parquet(OUT/f'R{n}_eligibility.parquet',index=False)
        positives=int(frame.loc[ok,'corrected_label'].sum())
        summary.append(dict(N=n,label_eligible=len(ok),eligible=ok.sum(),excluded=(~ok).sum(),retention_label=ok.mean(),
                            retention_region8=ok.sum()/elig[8].sum(),scenes=frame[ok].scene_id.nunique(),
                            positive=positives,negative=ok.sum()-positives,prevalence=positives/ok.sum(),
                            optical_only=(reason=='optical_only').sum(),sar_only=(reason=='sar_only').sum(),both=(reason=='both').sum(),
                            nonfinite=(reason=='nonfinite_feature').sum()))
        frame['Region8_eligible']=elig[8]
        for group in ('geography','scene_id','corrected_label','historical_split'):
            for key,z in frame.groupby(group,sort=True):
                ret.append(dict(N=n,group=group,key=key,total=len(z),region8=z.Region8_eligible.sum(),eligible=z.eligible.sum(),
                                retention_label=z.eligible.mean(),retention_region8=z.eligible.sum()/z.Region8_eligible.sum() if z.Region8_eligible.sum() else np.nan))
        for num,c in frame.loc[~ok,'failed_regions'].value_counts().items():failed.append(dict(N=n,failed_cells=num,patches=c))
    write('native_summary',summary);write('retention_by_group',ret);write('failed_regions',failed)
    return elig

def cohort_folds(elig):
    retention=[];summaries=[];screen=[];roles=[];strata=[];times=[];excluded=[];common_group=[]
    archived={(f,role):pd.read_csv(D/f'folds/outer-{f:02d}'/role/'sample_manifest.csv') for f,mapping in p.fold_roles() for role in mapping}
    for name,limit in [('R8',8)]+[(f'K{n}',n) for n in K[1:]]+[('ALL',256)]:
        tick=perf_counter()
        ns=[n for n in K if n<=limit]
        mask=np.logical_and.reduce([elig[n] for n in ns])
        np.testing.assert_array_equal(mask,elig[limit])
        ids=BASE[mask].copy();ids['array_row']=ids.index
        d=OUT/'cohorts'/name;d.mkdir(parents=True)
        ids.to_parquet(d/'manifest.parquet',index=False)
        BASE[elig[8]&~mask].to_parquet(d/'excluded_from_R8.parquet',index=False)
        groups=ids.groupby('geography')
        for event,v in groups:
            common_group.append(dict(cohort=name,event=event,samples=len(v),positive=v.corrected_label.sum(),
                                     negative=len(v)-v.corrected_label.sum(),prevalence=v.corrected_label.mean(),scenes=v.scene_id.nunique()))
        min_event=min(len(v)/int((BASE[elig[8]].geography==e).sum()) for e,v in groups)
        both=(groups.corrected_label.nunique()==2).all() and groups.ngroups==9
        summaries.append(dict(cohort=name,grids=','.join(map(str,ns)),samples=len(ids),retention_R8=len(ids)/elig[8].sum(),
                              positive=ids.corrected_label.sum(),negative=len(ids)-ids.corrected_label.sum(),scenes=ids.scene_id.nunique(),
                              min_event_retention=min_event,both_classes=both))
        all_ok=True;all_identical=True
        construction=perf_counter()-tick;scale_time=0.
        for f,mapping in p.fold_roles():
            picks={};valid_fold=True
            available={role:ids[ids.event_id.isin(events)] for role,events in mapping.items()}
            for k in ['patch_id','scene_id','event_id','geography','catalog_s1_datetime']:
                sets=[set(z[k]) for z in available.values()];assert len(set.union(*sets))==sum(map(len,sets))
            for role_id,(role,pop) in enumerate(available.items()):
                target=p.CAPS[role];v=archived[(f,role)]
                keep=v.patch_id.isin(pop.patch_id)
                all_identical &= bool(keep.all())
                retention.append(dict(cohort=name,fold=f,role=role,archived=len(v),retained=keep.sum(),excluded=(~keep).sum()))
                for q in v.loc[~keep,'patch_id']:excluded.append(dict(cohort=name,fold=f,role=role,patch_id=q))
                tick=perf_counter()
                pop_strata=pop.groupby(['event_id','corrected_label']).size()
                ok=len(pop)>=target and pop.corrected_label.nunique()==2 and len(pop_strata)==2*len(mapping[role])
                status='preserved' if keep.all() else 'candidate resample'
                selected=None
                if ok:
                    try:
                        if keep.all():selected=pop.set_index('patch_id',drop=False).loc[v.patch_id]
                        else:selected=p.sample_rows(pop,target,np.random.SeedSequence([p.SEED,f,role_id]))
                        assert len(selected)==target and selected.patch_id.is_unique
                        assert len(selected.groupby(['event_id','corrected_label']))==len(pop_strata)
                    except ValueError:
                        ok=False
                if not ok:status='infeasible'
                valid_fold &= bool(ok)
                roles.append(dict(cohort=name,fold=f,role=role,events=','.join(map(str,mapping[role])),available=len(pop),
                                  positives=int(pop.corrected_label.sum()),negatives=len(pop)-int(pop.corrected_label.sum()),
                                  target=target,feasible=ok,status=status))
                for k,count in pop_strata.items():
                    ev,cl=k
                    sel=int(((selected.event_id==ev)&(selected.corrected_label==cl)).sum()) if selected is not None else 0
                    strata.append(dict(cohort=name,fold=f,role=role,event=ev,label=cl,available=count,selected=sel))
                if ok:
                    picks[role]=selected
                    path=d/f'outer-{f:02d}'/role;path.mkdir(parents=True)
                    selected[KEYS+['array_row']].assign(order=np.arange(len(selected))).to_csv(path/'sample_manifest.csv',index=False)
                    v.assign(retained=keep).to_csv(path/'archived_retention.csv',index=False)
                construction+=perf_counter()-tick
            all_ok &= valid_fold
            if not valid_fold:continue
            for n in ns:
                rr={k:np.asarray(read(n,'raw')[v.array_row.to_numpy()]) for k,v in picks.items()}
                assert all(np.isfinite(v).all() for v in rr.values())
                tick=perf_counter();mu,sd=p.fit_standardizer(rr['train'])
                np.testing.assert_array_equal(mu,np.mean(rr['train'],axis=0,dtype=np.float64))
                outputs={k:p.transform(v,mu,sd) for k,v in rr.items()}
                scale_time+=perf_counter()-tick
                fit=d/f'outer-{f:02d}'
                np.savez(fit/f'R{n}_scaler.npz',mean=mu,scale=sd,constant=np.std(rr['train'],axis=0,dtype=float)<1e-8,
                         train_sha=hashes(rr['train']),train_manifest_sha=sha(fit/'train/sample_manifest.csv'))
                for k in rr:
                    np.savez(fit/k/f'R{n}.npz',X=outputs[k],raw=rr[k],y=picks[k].corrected_label.to_numpy(dtype=np.int8),
                             patch_id=picks[k].patch_id.to_numpy(dtype=str))
                if n==8 and f in p.EVENTS[:3] and all(roles[-3+i]['status']=='preserved' for i in range(3)):
                    for k,v in outputs.items():
                        np.testing.assert_array_equal(v,np.load(D/f'folds/outer-{f:02d}'/k/'X.npy'))
        screen.append(dict(cohort=name,global_retention_pass=len(ids)/elig[8].sum()>=.90,event_retention_pass=min_event>=.80,
                           both_classes=both,fold_mapping=True,sample_quota=all_ok,numerical_checks=True,all_archived=all_identical,
                           passed=len(ids)/elig[8].sum()>=.90 and min_event>=.8 and both and all_ok))
        times.append(dict(cohort=name,construction_s=construction,scaling_s=scale_time))
    for k,z in [('cohort_summary',summaries),('cohort_distribution',common_group),('archived_retention',retention),
                ('fold_feasibility',roles),('fold_strata',strata),('feasibility_screen',screen),('cohort_timing',times),
                ('archived_exclusions',pd.DataFrame(excluded,columns=['cohort','fold','role','patch_id']))]:write(k,z)

def sample_examples(elig):
    # Use only the seven training events in the Ghana outer fold.
    mapping=dict(p.fold_roles())[2]['train']
    allowed=BASE.event_id.isin(mapping).to_numpy()
    counts=read(256,'count')
    full=(counts==4).all(axis=(1,2))
    chosen={}
    for key,selector in [('fully_valid',full),('partial_eligible',~full&elig[256]),('excluded_at_R256',elig[8]&~elig[256])]:
        ix=np.flatnonzero(allowed&selector)
        if len(ix):chosen[key]=int(ix[0])
    for tag,idx in chosen.items():
        row=LABEL.iloc[idx];g=MAN[MAN.scene_id==row.scene_id]
        with rasterio.open(row.label_source) as ds:target=archive.grid(ds)
        aligned=[];masks=[]
        for path,indexes in zip((row.s1_source,row.s2_source),archive.BANDS.values()):
            with rasterio.open(path) as ds:
                vals=ds.read(indexes);valid=ds.read_masks(indexes)>0;source=archive.grid(ds)
            for value,mask in zip(vals,valid):
                v,valid_mask=p.align_sensor(value,mask,source,target)
                aligned.append(v[row.row:row.row+32,row.col:row.col+32]);masks.append(valid_mask[row.row:row.row+32,row.col:row.col+32])
        np.savez(OUT/f'example_{tag}.npz',patch_id=row.patch_id,sensor=aligned,mask=masks,
                 **{f'R{n}_{k}':read(n,k)[idx] for n in K for k in ('raw','count')})

def main():
    assert (OUT/'nested_verification.csv').exists()
    scale_resources();elig=native();cohort_folds(elig);sample_examples(elig)

if __name__=='__main__':main()
