"""Event-level inference, engineering estimates, and report inputs."""
from audit_b import *
from scipy.stats import spearmanr
D=pd.read_csv(OUT/'consolidated.csv')
frozen=D.query("variant=='frozen'")
agg=frozen.groupby(['event','model'])[FI].mean()
ev=agg.roc_auc.unstack()
ev.to_csv(OUT/'event_auc.csv')
macro=agg.groupby('model').mean()
macro['event_sd']=ev.std()
macro['seed_sd']=frozen.groupby(['event','model']).roc_auc.std().groupby('model').mean()
macro['worst_auc']=ev.min()
macro['worst_event']=ev.idxmin()
old=pd.read_csv(B/'macro.csv').set_index('model')
cr=pd.read_csv(OUT/'classification_resources.csv').groupby('model')[['fit_s','inference_s']].mean()
for k in ('fit_s','inference_s'):
    macro[k]=old[k].reindex(macro.index).combine_first(cr[k])
macro.to_csv(OUT/'macro.csv')
D.groupby(['variant','event','model'])[FI].mean().groupby(['variant','model']).mean().to_csv(OUT/'threshold_transfer.csv')
q=frozen.set_index(['model','event_id','event','seed'])
pilot={EVENTS[f] for f,s in PILOT}
idx=np.random.default_rng(14007).integers(0,9,(20000,9))
all_del=[];all_event=[];all_means=[];sensitivity=[];screen=[]
primary=CFG['primary']
secondary=CFG['secondary']+[[j,c] for j in H for c in ('C4','C6')]
for mode in ('std','raw'):
    for left,right in dict.fromkeys(tuple(z) for z in primary+secondary):
        x=mode+'-'+left;y=mode+'-'+right if right in H else right
        tag=x+' − '+y;is_primary=[left,right] in primary
        diff=(q.loc[x,FI]-q.loc[y,FI]).reset_index()
        means=diff.groupby('event')[FI].mean()
        AUC=means.roc_auc
        boot=AUC.to_numpy()[idx].mean(axis=1)
        worst=diff.loc[diff.roc_auc.idxmin()]
        all_means.append(dict(contrast=tag,mode=mode,primary=is_primary,**means.mean(),
                              ci_low=np.quantile(boot,.025),ci_high=np.quantile(boot,.975),
                              wins=(AUC>0).sum(),pair_wins=(diff.roc_auc>0).sum(),event_sd=AUC.std(),
                              seed_sd=diff.groupby('event').roc_auc.std().mean(),worst_event=AUC.idxmin(),
                              worst_event_auc=AUC.min(),worst_pair_event=worst.event,worst_pair_seed=worst.seed,
                              worst_pair_auc=worst.roc_auc,india_macro_contribution=AUC['India']/9))
        all_del.append(diff.assign(contrast=tag));all_event.append(means.reset_index().assign(contrast=tag))
        if not is_primary:continue
        non=diff[~diff.event.isin(pilot)]
        subset=np.array([(f,s) not in PILOT for f,s in zip(diff.event_id,diff.seed)])
        parts={'all':diff,'six non-pilot events':non,'exclude exact pilot':diff[subset],
               'pilot events other seeds':diff[subset&diff.event.isin(pilot)],
               **{f'without {z}':diff[diff.event!=z] for z in EVENTS.values()}}
        for scope,g in parts.items():
            g=g.groupby('event')[FI].mean()
            sensitivity.append(dict(contrast=tag,scope=scope,**g.mean()))
        if right in ('H7','H10'):
            g=means.mean();pr=non.groupby('event').roc_auc.mean().mean();wi=AUC.drop('India').mean()
            values=dict(contrast=tag,macro_auc=g.roc_auc,event_wins=(AUC>0).sum(),nonpilot_auc=pr,without_india_auc=wi,
                        worst_event_auc=AUC.min(),delta_log_loss=g.log_loss,delta_brier=g.brier)
            values['passes']=g.roc_auc>=.005 and values['event_wins']>=6 and pr>0 and wi>0 and AUC.min()>=-.02 and g.log_loss<=.02 and g.brier<=.01
            screen.append(values)
for name,v in [('pair_seeds',pd.concat(all_del)),('pair_events',pd.concat(all_event)),('contrasts',all_means),('sensitivity',sensitivity),('screen',screen)]:save(name,v)
rec=pd.read_csv(OUT/'reconstruction_scores.csv')
metrics=['r2','rmse','mae','explained_variance','pearson','spearman']
re=rec.groupby(['target','role','event','seed'])[metrics].mean()
re.reset_index().to_csv(OUT/'reconstruction_event_seed.csv',index=False)
res=[]
for (target,role),g in re.groupby(level=[0,1]):
    gs=g.reset_index().groupby('event')[metrics].mean();worst=g.r2.idxmin()
    sl=rec[(rec.target==target)&(rec.role==role)]
    obs=sl.groupby('observable').r2.mean()
    res.append(dict(target=target,role=role,**gs.mean(),worst_event=gs.r2.idxmin(),worst_event_r2=gs.r2.min(),
                    worst_pair=worst[2],worst_seed=worst[3],worst_pair_r2=g.r2.min(),
                    worst_observable=obs.idxmin(),worst_observable_r2=obs.min()))
save('reconstruction_summary',res)
association=[]
for target in a.NAMES:
    error=re.loc[(target,'evaluation')].groupby('event').rmse.mean()
    markers={'H8–H7 ROC':ev['std-H8']-ev['std-H7'],'H8–H10 ROC':ev['std-H8']-ev['std-H10'],
             'E0-M4 ROC':ev['E0-M4'],'H8 log-loss':agg.log_loss.unstack()['std-H8'],'H8 Brier':agg.brier.unstack()['std-H8']}
    for name,v in markers.items():
        association.append(dict(target=target,endpoint=name,spearman=spearmanr(error.loc[v.index],v).statistic))
save('associations',association)
scale=[]
for aa,bb in [(4,2),(4,4),(8,4),(8,8),(16,8),(16,16)]:
    n=aa*bb;edge=2*n-aa-bb
    assert edge==aa*(bb-1)+bb*(aa-1)
    scale.append(dict(N=n,grid=f'{aa}×{bb}',region=f'{32//aa}×{32//bb}',pixels=1024//n,edges=edge,
                      A_M2=2*n+2,A_M4=3*n+edge+1,T1=3*n+1,T2=3*n+9*edge+1,
                      E0_gates=11*n+3*edge,E0_CNOT=3*edge,dense_bytes=f'2^{n+4}',classical='O(N+E) after pooling'))
save('scaling',scale)
arch_rows=[
 ('C6','91','0','Learned raw-feature tanh','Linear in grid input at fixed hidden width','Transfer of learned nonlinear basis'),
 ('C4','support-vector dependent','0','Balanced RBF, kernel evaluation against supports','Feature width and support count drive cost','Support growth and event calibration'),
 ('A-M2','18 effective','0','Exact separable mean-Z representation','Linear local features','Probability and threshold transfer at larger N'),
 ('A-M4','35 effective','0','Geographical products with shared rank-one structure','Linear in N+E','Incremental merit of spatial products'),
 ('T1','25','0','Deterministic 24-column trig basis','Linear in N','Matched regularization and conditioning'),
 ('T2','115','0','Unrestricted 3×3 neighboring trig coefficients','Linear in N+E','Transfer of unrestricted edge products'),
 ('E1-M4','91 nominal / 35 effective','8q / 88 gates / 0 CX','Exact product/analytical realization','Exact linear analytical path','Representation and optimization at larger N'),
 ('E0-M4','91 nominal','8q / 118 gates / 30 CX','Entangled joint-observable reference','Dense exponential; structured simulation unresolved','Contribution beyond matched controls'),
 ('std-H8','99 nominal','E0 inherited','Raw and joint E0 readout','E0 extraction dominates','Whether positive effects generalize across preprocessing and grids'),
 ('std-H11','100 active','0','C6 hidden products, non-geographical','Linear feature map at fixed hidden/pair counts','Role of supervised upstream MLP at scale')]
rows=[]
for tag,count,resources,interpretation,scaling,unresolved in arch_rows:
    z=macro.loc[tag]
    rows.append(dict(model=tag,**z[['roc_auc','pr_auc','f1','log_loss','brier','worst_event','worst_auc','fit_s','inference_s']].to_dict(),
                     fitted=count,quantum_resources=resources,interpretation=interpretation,scalability=scaling,open_question=unresolved))
save('architecture_matrix',rows)
