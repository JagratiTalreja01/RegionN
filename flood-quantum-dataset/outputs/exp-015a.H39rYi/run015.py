"""Verify the signed-label and Region8 replay before processing finer grids."""
import json,sys,hashlib,resource,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import numpy as np
import pandas as pd
import rasterio
from ast import literal_eval
import region_n as rn

OUT=Path(__file__).resolve().parent
D=OUT.parent/'exp-009d.Plp2nj'
C=OUT.parent/'exp-009c.q14yUz'
sys.path[:0]=[str(D),str(C)]
import preprocessing as p
import reconstruct as archive
from label_policy import classify_patch
cfg=json.loads((OUT/'config.json').read_text())
GRIDS=cfg['grids']
MAN=pd.read_parquet(D/'dataset-v1/manifest.parquet')
assert len(MAN)==70179 and MAN.patch_id.is_unique and set(MAN.historical_split)=={'train','val'}
assert MAN.annotation_eligible.sum()==56198 and MAN.included.sum()==56178
LABEL=MAN[MAN.annotation_eligible].reset_index(drop=True)
OLD=pd.read_parquet(D/'dataset-v1/eligible_region8_raw.parquet').set_index('patch_id')
SOURCES=pd.read_csv(D/'dataset-v1/source_rasters.csv')
CAT=pd.read_csv(archive.SCENES).set_index('scene_id')
SCENES=list(MAN.groupby('scene_id',sort=True).indices)
ELIGIBLE_INDEX={k:i for i,k in enumerate(LABEL.patch_id)}

def sha(q):
    with open(q,'rb') as v:return hashlib.file_digest(v,'sha256').hexdigest()

def write(name,rows):pd.DataFrame(rows).to_csv(OUT/f'{name}.csv',index=False)

def prepare():
    assert Path(sys.prefix).name=='region_quantum'
    assert subprocess.check_output(['git','branch','--show-current'],text=True).strip()=='region-n-revision'
    assert p.EPS==1e-6 and p.COVERAGE==.5
    hashes={}
    for line in (D/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split(maxsplit=1)
        q=D/name.lstrip('*')
        assert sha(q)==digest,q
        hashes[str(q)]=digest
    for q in [C/'label_policy.py',archive.SCENES,OUT/'config.json',OUT/'region_n.py',OUT/'run015.py',OUT/'run.sh']:
        hashes[str(q)]=sha(q)
    upstream=json.loads((D/'verified_input_sha256.json').read_text())
    for q in [C/'label_policy.py',archive.SCENES]:
        if str(q) in upstream:assert sha(q)==upstream[str(q)]
    (OUT/'reference_hashes.json').write_text(json.dumps(hashes,indent=2))
    use=SOURCES[SOURCES.scene_id.isin(SCENES)]
    assert len(use)==len(SCENES)*7
    use.to_csv(OUT/'source_rasters.csv',index=False)
    MAN.to_parquet(OUT/'archived_candidates.parquet',index=False)
    verify_synthetic()

def verify_synthetic():
    s=np.ones((1,6,32,32),np.float32);mask=np.ones_like(s,bool)
    for i in (1,5):s[:,i]=0
    expected=p.region_features(s,mask)[0]
    assert np.isfinite(expected).all()
    archived_edges=json.loads((OUT.parent/'exp-012a.lXoRD5/config.json').read_text())['edges']['E0']
    assert [list(v) for v in rn.edges(4,2)]==archived_edges
    for a,b in GRIDS:
        n=a*b;pix=1024//n;x=np.arange(1024).reshape(1,32,32)
        cell=rn.cells(x,a,b)
        np.testing.assert_array_equal(np.sort(cell.ravel()),np.arange(1024))
        for i in range(n):
            row,col=divmod(i,b)
            np.testing.assert_array_equal(cell[0,i],x[0,row*(32//a):(row+1)*(32//a),col*(32//b):(col+1)*(32//b)].ravel())
        assert len(set(rn.edges(a,b)))==2*n-a-b
        for l,r in rn.edges(a,b):
            ll,lc=divmod(l,b);rl,rc=divmod(r,b)
            assert abs(ll-rl)+abs(lc-rc)==1
        for removed in (0,pix//2,pix//2+1,pix):
            work=s.copy();valid=mask.copy()
            loc=cell[0,0,:removed]
            work[0,3].flat[loc[::2]]=np.inf
            work[0,3].flat[loc[1::2]]=np.nan
            pr=rn.proxies(work,valid)
            count,mean,var=rn.extract(pr,a,b)
            assert count[0,0,0]==pix-removed and count[0,1,0]==pix
            assert rn.eligibility(count,mean)[0]==(removed<=pix//2)
            np.testing.assert_array_equal(rn.extract(pr,a,b)[0],count)
        valid=mask.copy();valid[0,0].flat[cell[0,0,:pix//2]]=False
        valid[0,1].flat[cell[0,0,pix//2:]]=False
        count,mean,_=rn.extract(rn.proxies(s,valid),a,b)
        assert count[0,1,0]==0 and count[0,0,0]==pix and not rn.eligibility(count,mean)[0]
    np.testing.assert_array_equal(expected,rn.combine(rn.extract(rn.proxies(s,mask),4,2)[1]))
    raw=np.zeros((32,32),dtype=np.int16)
    raw.flat[:103]=1;assert classify_patch(raw).label==1
    raw.flat[:103]=0;raw.flat[:102]=-1;assert classify_patch(raw).label==0
    raw.flat[102]=-1;assert classify_patch(raw).label is None
    (OUT/'synthetic_checks.json').write_text(json.dumps({'status':'pass','grids':GRIDS,'cases':['constant valid','valid zero','NaN/Inf','all invalid','50% exact and below','paired sensor masks','edge and cell indexing','signed label gate','determinism']},indent=2))

def scene_task(scene):
    t=perf_counter();g=MAN[MAN.scene_id==scene]
    cat=CAT.loc[scene]
    assert set(g.event_id)=={cat.event_id} and set(g.geography)=={cat.event_location} and set(g.historical_split)=={cat.official_split}
    source=SOURCES[SOURCES.scene_id==scene]
    for q,df in source.groupby('raw_path'):assert sha(q)==df.sha256.iloc[0],q
    offsets=list(zip(g.row,g.col))
    assert all(0<=rr<=480 and 0<=cc<=480 and rr%32==cc%32==0 for rr,cc in offsets)
    assert all(x==f'{scene}_{rr}_{cc}' for x,(rr,cc) in zip(g.patch_id,offsets))
    with rasterio.open(g.label_source.iloc[0]) as ds:
        target=archive.grid(ds);lab=ds.read(1)
        assert target.shape==(512,512) and ds.crs.to_string()=='EPSG:4326' and lab.dtype.kind=='i'
        np.testing.assert_allclose(ds.bounds,cat[['west','south','east','north']].astype(float),atol=1e-10,rtol=0)
    for row,raw in zip(g.itertuples(index=False),archive.windows(lab,offsets)):
        result=classify_patch(raw)
        assert result.status==row.annotation_status
        assert result.valid==row.valid_label_pixels and result.water==row.water_pixels
        assert result.nodata==row.nodata_label_pixels and result.non_water==row.non_water_pixels
        assert result.valid_fraction==row.valid_annotation_fraction
        assert result.label==(None if pd.isna(row.corrected_label) else int(row.corrected_label))
        assert result.water_fraction==(None if pd.isna(row.water_fraction) else row.water_fraction)
    loads=perf_counter()-t;align=0.;matched=0;stack=[];masks=[];max_delta=0.
    for key,indexes in archive.BANDS.items():
        path=g['s1_source' if key=='S1Hand' else 's2_source'].iloc[0]
        tick=perf_counter()
        with rasterio.open(path) as ds:
            grid=archive.grid(ds);raw=ds.read(indexes);mask=ds.read_masks(indexes)>0
            assert grid.shape==target.shape and grid.crs==target.crs
            actual=source[source.raw_path==path]
            assert actual.band.tolist()==list(indexes)
            assert all(tuple(grid.transform)==tuple(literal_eval(v)) for v in actual.affine)
            assert all(actual.exact_label_grid==(grid==target))
        loads+=perf_counter()-tick
        tick=perf_counter()
        for value,valid in zip(raw,mask):
            x,v=p.align_sensor(value,valid,grid,target)
            stack.append(x);masks.append(v);matched+=int(grid==target)
        align+=perf_counter()-tick
    tick=perf_counter()
    label=g[g.annotation_eligible]
    if label.empty:
        return dict(scene=scene,candidates=len(g),label_eligible=0,region8=0,source_count=3,
                    exact_sensor_bands=matched,max_abs=0.,max_rel=0.,load_label_hash_s=loads,reprojection_s=align,
                    replay_cache_s=perf_counter()-tick,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    offsets=list(zip(label.row,label.col))
    sen=archive.windows(np.array(stack),offsets);mask=archive.windows(np.array(masks),offsets)
    old,op,rad=p.region_features(sen,mask)
    included=(op.min(1)>=.5)&(rad.min(1)>=.5)&np.isfinite(old).all(1)
    np.testing.assert_array_equal(included,label.included)
    expected=np.stack(OLD.loc[label.loc[included,'patch_id'],'region8_raw']) if included.any() else old[included]
    cols=list(range(8))
    for k,mat in [('optical',op),('sar',rad)]:
        np.testing.assert_array_equal(mat,label[[f'{k}_coverage_r{i}' for i in cols]].to_numpy())
    np.testing.assert_array_equal(old[included],expected)
    proxy=rn.proxies(sen,mask)
    nn,means,var=rn.extract(proxy,4,2)
    np.testing.assert_array_equal(old,rn.combine(means))
    np.testing.assert_array_equal(nn[:,0]/128,op);np.testing.assert_array_equal(nn[:,1]/128,rad)
    ixx=np.array([ELIGIBLE_INDEX[x] for x in label.patch_id],dtype=int)
    dest=OUT/'cache'/f'{SCENES.index(scene):03d}.npz'
    tmp=dest.with_suffix('.partial.npz')
    np.savez(tmp,indices=ixx,proxy=proxy)
    tmp.rename(dest)
    return dict(scene=scene,candidates=len(g),label_eligible=len(label),region8=int(included.sum()),source_count=3,
                exact_sensor_bands=matched,max_abs=0.,max_rel=0.,load_label_hash_s=loads,reprojection_s=align,
                replay_cache_s=perf_counter()-tick,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def replay():
    for q,h in json.loads((OUT/'reference_hashes.json').read_text()).items():assert sha(q)==h,q
    (OUT/'cache').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=[]
        for j,row in enumerate(pool.map(scene_task,SCENES),1):
            rows.append(row)
            if j%30==0:print(f'Replayed {j}/{len(SCENES)} scenes.',flush=True)
    assert sum(x['region8'] for x in rows)==56178
    write('region8_replay',rows)
    print('Exact Region8 replay passed for 56,178 eligible vectors and 70,179 signed label windows.',flush=True)

def verify_pair(prev,cur,coarse,fine):
    nc,mc,ec=prev;nf,mf,ef=cur
    a,b=coarse;c,d=fine
    parent=np.array([(i//(c//a))*b+j//(d//b) for i in range(c) for j in range(d)])
    assert (np.bincount(parent)==2).all()
    ca=np.stack([np.flatnonzero(parent==j) for j in range(a*b)])
    n=nf[:,:,ca].sum(3)
    np.testing.assert_array_equal(n,nc)
    sums=(np.where(nf>0,mf,0)*nf)[:,:,ca].sum(3)
    val=np.divide(sums,n,where=n>0,out=np.full_like(sums,np.nan))
    np.testing.assert_allclose(mc,val,atol=1e-10,rtol=0,equal_nan=True)
    assert np.all(~ef|ec),'Nested eligibility violation'
    both=nc==1024//(a*b)
    finevec=rn.combine(mf)
    allow=both.all(1)
    coarsevec=rn.combine(mc)
    error=np.abs(finevec[:,ca].mean(2)-coarsevec)
    v=np.abs(val-mc)
    within=np.nan_to_num((mf[:,:,ca]-mc[:,:,:,None])**2,nan=0).mean((1,2,3))
    return dict(max_weighted=float(np.nanmax(v)),max_fully_valid=float(error[allow].max(initial=0.)),
                fully_valid_cells=int(allow.sum()),within=within)

def larger():
    replay=pd.read_csv(OUT/'region8_replay.csv')
    assert len(replay)==len(SCENES) and replay.region8.sum()==56178
    n=len(LABEL)
    out={a*b:{k:np.lib.format.open_memmap(OUT/f'R{a*b}_{k}.npy',mode='w+',dtype=dtype,shape=shape)
              for k,dtype,shape in [('count',np.uint8,(n,2,a*b)),('proxy_means',np.float64,(n,2,a*b)),
                                    ('pixel_variance',np.float32,(n,2,a*b)),('raw',np.float32,(n,a*b)),
                                    ('eligibility',np.bool_,(n,)),('within_parent',np.float32,(n,))]} for a,b in GRIDS}
    checks=[];costs=[];covered=np.zeros(n,bool)
    for ds in sorted((OUT/'cache').glob('*.npz')):
        t=perf_counter()
        with np.load(ds) as f:indices=f['indices'];pr=f['proxy']
        assert not covered[indices].any()
        covered[indices]=True
        load=perf_counter()-t;prev=None;oldgrid=None
        for a,b in GRIDS:
            size=a*b;start=perf_counter();counts,means,var=rn.extract(pr,a,b);extract=perf_counter()-start
            start=perf_counter();ok=rn.eligibility(counts,means);elig=perf_counter()-start
            x=out[size]
            for key,val in [('count',counts),('proxy_means',means),('pixel_variance',var),('raw',rn.combine(means)),('eligibility',ok)]:
                x[key][indices]=val
            if prev is not None:
                check=verify_pair(prev,(counts,means,ok),oldgrid,(a,b))
                x['within_parent'][indices]=check.pop('within')
                checks.append(dict(cache=ds.name,N=size,**check))
            else:x['within_parent'][indices]=0.
            prev=(counts,means,ok);oldgrid=(a,b)
            costs.append(dict(cache=ds.name,N=size,cache_load_s=load,extract_s=extract,eligibility_s=elig))
    assert covered.all()
    for k in out.values():
        for f in k.values():f.flush()
    np.testing.assert_array_equal(out[8]['eligibility'],LABEL.included)
    write('nested_verification',checks);write('production_timing',costs)
    assert max(x['max_fully_valid'] for x in checks)<=1e-6
    print('All grids completed; nested eligibility and weighted sensor rollups verified.',flush=True)

if __name__=='__main__':{'prepare':prepare,'replay':replay,'larger':larger}[sys.argv[1]]()
