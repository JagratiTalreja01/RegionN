"""Build the final report only after verified production, audits and figures."""
from dense015c import *
import re
from datetime import datetime
from zoneinfo import ZoneInfo
R=OUT.parent.parent.parent/'research'
def rd(x):return pd.read_csv(OUT/f'{x}.csv')
def table(d):
    def format_cell(v):
        if pd.isna(v):return '—'
        if isinstance(v,(bool,np.bool_)):return 'Pass' if v else 'Fail'
        if isinstance(v,(float,np.floating)):return f'{v:.4g}' if 0<abs(v)<.001 or abs(v)>=1e6 else f'{v:.4f}'
        return str(v).replace('|','/')
    return '| '+' | '.join(map(str,d.columns))+' |\n| '+' | '.join(['---']*len(d.columns))+' |\n'+'\n'.join(
        '| '+' | '.join(map(format_cell,row))+' |' for row in d.itertuples(index=False,name=None))
T=rd('consolidated')
M=rd('macro')
D=rd('contrasts')
E=rd('entropy')
G=rd('training_geometry')
H=rd('training_history')
SC=rd('screen')
COST=rd('costs')
TIM=rd('inference_timing_summary')
ledger=rd('production_resource_ledger')
assert len(T)==300 and ledger.optimizer_states.sum()==3072000
assert len(SC)==5
phys=read(OUT/'runtime_decision.json')['selected']
r=rd('preflight_runtime_summary').set_index(['N','batch'])
num=rd('numerical')
duration=re.search(r'Elapsed .*?: ([\d:.]+)',(OUT/'production.log').read_text()).group(1)
pics={x.stem for x in OUT.glob('*.png')}
assert len(pics)==18 and pics=={x.stem for x in OUT.glob('*.pdf')}
S=H[H.step.isin([0,120,250,500,750,1000])].pivot(index=['N','event'],columns='step',values='monitor_loss').reset_index()
S.columns=[str(x) for x in S.columns]
late=H[H.step>900].groupby(['N','event'])[['loss','gradient_norm','update_norm']].mean().reset_index()
F=T[T.variant=='frozen'].set_index(['N','model','event'])
w=F.groupby(level=[0,1]).roc_auc.min().rename('worst_event_roc').reset_index()
M=M.merge(w,on=['N','model'])
main=D[D.kind=='primary'].reset_index(drop=True).assign(contrast=list('ABCDE'))
mech=D[D.kind.isin(['joint uptake','standardized joint uptake','raw joint uptake','readout','hybrid','raw_resolution','standardized_raw','reference'])]
diff={'M4 scale':main.iloc[0].roc_auc,'H8 scale':main.iloc[1].roc_auc,'M4 joint R16':main.iloc[2].roc_auc,
      'H8 vs H7 R16':main.iloc[3].roc_auc,'H8 vs H10 R16':main.iloc[4].roc_auc}
today=datetime.now(ZoneInfo('America/New_York')).date().isoformat()
columns=['N','model','roc_auc','worst_event_roc','pr_auc','average_precision','f1','log_loss','brier']
vals=M.set_index(['N','model'])
ent=E.assign(kind=np.where(E.partition.str.startswith('q'),'single qubit',E.partition)).groupby(['N','stage','kind'])[['entropy_bits','entropy_normalized']].mean().reset_index()
refs=['C4','C6','A-M2','A-M4','T2']
qbest=M[M.model.isin(['M1','M2','M3','M4','M5','M6','std-H7','std-H8','raw-H7','raw-H8'])].sort_values('roc_auc',ascending=False).iloc[0]
beat=[]
for n in (8,16):
    selected=[tag for tag in refs if vals.loc[(n,'M4'),'roc_auc']>vals.loc[(n,tag),'roc_auc']]
    bes=[tag for tag in refs if vals.loc[(n,'std-H8'),'roc_auc']>vals.loc[(n,tag),'roc_auc']]
    beat.append(f"Region{n} M4 exceeded {', '.join(selected) if selected else 'none of the five principal classical references'}. Standardized H8 exceeded {', '.join(bes) if bes else 'none of those references'}.")
c6_8=float(vals.loc[(8,'C6'),'roc_auc'])
stage=rd('training_geometry').query("group=='C'").groupby(['N','stage']).abs_mean.mean()
z0=ent[ent.kind=='single qubit'].set_index(['N','stage']).entropy_normalized
ti=TIM.set_index(['N','path'])['median']
first=main.iloc[0]
forecast=phys['estimated_total_s']/3600
part1=f"""# EXP-015C — Matched entangled scaling from Region8 to Region16

Completed on {today} on `region-n-revision`, using the frozen `region_quantum` environment.

Region16 M4 changed macro ROC-AUC by {diff['M4 scale']:+.5f} versus matched Region8 M4. Standardized H8 changed by {diff['H8 scale']:+.5f}. {int(SC.passed.sum())} of five prespecified screens passed. This is a retrospective three-event pilot with shared training coverage between folds and prior event exposure.

## Frozen configuration and verification

Used the exact K64 Ghana, India and Cambodia ordered training, calibration and evaluation arrays at Region8 and Region16, with 4,000/2,000/2,000 rows and seed 7. Archived train-only scalers, signed labels and P2 policy were retained. Replayed 42 classical archive arms from EXP-015B/EXP-015B2 seed-7 artifacts, including all six C6 fits at the iteration cap. These references share the cohort; historical Region8 entangled weights did not meet the K64 reuse requirements.

The prompt takes precedence over the planning note. H1 and M6 were included explicitly. H11 is the archived X+K arm with 10/24 lexicographic products from nine frozen C6 tanh units. It matches X+J in width. H11-A uses X+A+K for an explicitly dimension-matched fully classical H8 comparison. Both standardized and raw variants were frozen. This adds a readout on existing features and leaves C6 and the circuit unchanged.

The archived NumPy batched state kernel was generalized to 16 qubits in complex128. The first import referenced a gate symbol through the wrong module and was corrected before checks; the attempt is preserved. Independent Qiskit tests used two fixed angle tensors and synthetic/training rows. Maximum state and observable errors were {num.state_error.max():.3g} and {num.observable_error.max():.3g}. The tested Region8 states matched the archive bit-for-bit. The tested microbatched SPSA objective and step matched the unbatched calculations exactly. Readouts use raw M observables, train-only H column standardization and prespecified raw H sensitivity. Region8 minibatch/delta draws matched all archive positions. Region16 reuses the R8 minibatch positions and takes perturbations from its own widened, archive-shaped draw stream. A seed across widths does not equate perturbations. Verified effective SPSA schedule indexing at updates 1, 120, 121, 122 and 1,000.

One R16 state uses 1 MiB; a batch of 256 uses 256 MiB before work buffers. Measured isolated full-batch RSS was {r.loc[(16,256),'peak_rss_kib']/1024:.1f} MiB (R8 {r.loc[(8,256),'peak_rss_kib']/1024:.1f} MiB). RSS includes work buffers, references and process overhead. The three-worker guarded forecast was {forecast:.2f} h with the required RAM reserve. Production ran in {duration} with three single-thread workers and 64-row microbatches joined before each full objective. New fits used 3,072,000 optimization states. Observable extraction, mechanism samples, timing and verification use separate counters. The global seal of 108 new thresholds preceded all new held-out extraction. The 42 archive thresholds stayed fixed.

"""
recovery=OUT/'recovery-20261127'/'RECOVERY.md'
if recovery.exists():
    recovery_link=f'../../flood-quantum-dataset/outputs/{OUT.name}/recovery-20261127/RECOVERY.md'
    part1=part1.replace(f'Production ran in {duration}',f'The resumed production command ran in {duration}')
    part1 += f'## Shutdown and deterministic recovery\n\nThe system powered off after all Region16 step-600 checkpoints. Exact updates 576–600 were replayed from the saved step-575 states, then production resumed at 601. Completed Region8 fits were preserved. Verification states were separate from production counters: 38,400 optimizer statevector evaluations across the three replay intervals. See the [recovery record]({recovery_link}) for checkpoint traces and boot evidence.\n\n'
if (OUT/'analysis_attempt1'/'analysis.log').exists():
    part1 += 'The automatic post-processing initially stopped at a readout metadata lookup: standardized and raw variants carried prefixes that the frozen design table omits. The preserved retry maps those names for resource accounting and independently rechecks the already sealed probabilities and decisions. It does not change the fits, thresholds, or predictions. Figure rendering also needed a retry after a loop index shadowed the figure handle in the reliability plot. The retry preserved all previously completed figure pairs.\n\n'
sections=[part1,(OUT/'preflight_tables.md').read_text()]
for title,x in [
 ('6 — Macro predictive metrics',M[columns]),
 ('7 — Event-specific predictive results',T.query("variant=='frozen'")[['N','model','event','roc_auc','pr_auc','f1','log_loss','brier','threshold']]),
 ('8 — Primary paired comparisons',main[['contrast','N','model','baseline_N','baseline',*events.values(),'roc_auc','pr_auc','f1','log_loss','brier','wins','worst','active_scalars','optimizer_s','evaluation_s']]),
 ('9 — Joint-observable and hybrid mechanism comparisons',mech[['kind','N','model','baseline_N','baseline',*events.values(),'roc_auc','pr_auc','f1','log_loss','brier','wins','worst']]),
 ('10 — Training and entanglement',S),
 ('11 — Practical screening independently by contrast',SC.assign(contrast=list('ABCDE'))),
 ('12 — Computational resource accounting',ledger),
 ('13 — Proposed structured simulation',pd.DataFrame([['Validation','Frozen dense R8/R16 checkpoints; exact untruncated MPS'],
    ['Ordering and approximation','Row-major, column-major and serpentine; bonded/truncation study'],
    ['Readout validation','Z, ZZ, probability, rank and frozen decisions'],
    ['Larger candidates','R32, R64, R128; preserve circuit order and topology']],
    columns=['phase','proposal']))]:
    sections.append('### Table '+title+'\n\n'+table(x))
    if title.startswith('10 '):
        for x in (late,ent,G.groupby(['N','stage','group'])[['mean','abs_mean','sd','effective_rank','mean_within_patch_var','mean_Z_saturation']].mean().reset_index()):
            sections.append(table(x))
    if title.startswith('12 '):sections.extend([table(TIM),table(COST.groupby(['N','model'])[['active_scalars','fit_s','evaluation_s','evaluation_readout_s','model_bytes']].mean().reset_index())])
get=lambda n,h,k,z:float(D[(D.kind==z)&(D.N==n)&(D.model==h)&(D.baseline==k)].roc_auc.iloc[0])
jchg=float(D.query("kind=='joint uptake'").roc_auc.iloc[0])
hchg=float(D.query("kind=='standardized joint uptake'").roc_auc.iloc[0])
rawchg=float(D.query("kind=='raw joint uptake'").roc_auc.iloc[0])
r16raw=float(D.query("kind=='raw_resolution'").roc_auc.iloc[0])
threshold_report=f"{qbest.model} at Region{qbest.N} had the highest eligible entangled or hybrid macro ROC-AUC ({qbest.roc_auc:.5f}), versus {c6_8:.5f} for same-cohort Region8 C6."
sections.append(f"""## Interpretation

- **Scaling and joint observables.** Region16 M4 versus Region8 gave ROC-AUC {first.roc_auc:+.5f}, PR-AUC {first.pr_auc:+.5f}, frozen F1 {first.f1:+.5f}, log-loss {first.log_loss:+.5f} and Brier {first.brier:+.5f}. Joint minus marginal ROC-AUC was {get(8,'M4','M5','readout'):+.5f} at Region8 and {get(16,'M4','M5','readout'):+.5f} at Region16. The difference of differences was {jchg:+.5f}. The standardized hybrid joint contribution changed by {hchg:+.5f}, compared with {rawchg:+.5f} in the raw sensitivity.
- **Hybrid and classical comparison.** Standardized Region16 H8 contrasted with H7 and H10 by {diff['H8 vs H7 R16']:+.5f} and {diff['H8 vs H10 R16']:+.5f} ROC-AUC. Its R16−R8 contrast was {diff['H8 scale']:+.5f} standardized and {r16raw:+.5f} raw. {beat[0]} {beat[1]} {threshold_report} Tables 8 and 9 report probability and threshold changes separately. The predeclared standardization sensitivity does not change the primary endpoint.
- **Mechanism.** Mean absolute connected correlation from initial to final was {stage.loc[8,'initial']:.5f}→{stage.loc[8,'final']:.5f} at R8 and {stage.loc[16,'initial']:.5f}→{stage.loc[16,'final']:.5f} at R16. Mean single-qubit entropy in bits changed {z0.loc[8,'initial']:.5f}→{z0.loc[8,'final']:.5f} and {z0.loc[16,'initial']:.5f}→{z0.loc[16,'final']:.5f}. The two spatial cuts split the qubits into equal halves along rows or columns, normalized by the logarithm of the smaller subsystem’s dimension. Correlations and pure-state entropy characterize the fixed training examples. They do not establish a causal connection to held-out scores.
- **Cost.** Controlled uncached M4 inference rose from {ti.loc[8,'M4 end-to-end']:.4g} to {ti.loc[16,'M4 end-to-end']:.4g} s per 256 rows, versus {ti.loc[16,'M4 cached']:.4g} s for the Region16 cached head and {ti.loc[16,'C6']:.4g} s for same-grid C6. These are local CPU timings. Measurement setting count alone gives no shot or hardware estimate.

A nine-event, five-seed dense replication would scale substantially beyond this three-event pilot and needs fresh runtime authorization and a structured simulation feasibility study. The [structured simulation proposal](./EXP-016_PROPOSED.md) starts with exact dense checkpoint replay and tests MPS orderings, bond dimensions, truncation and frozen prediction agreement. The [hardware follow-up](./HARDWARE_PROPOSED.md) separates finite-shot estimator covariance, hardware routing and depths, NISQ and fault-tolerant questions. Quantum computational advantage remains unestablished. The experiment did not run new tensor-network, finite-shot, noise, hardware or larger-grid training.

## Reproducibility

The [output directory](../../flood-quantum-dataset/outputs/{OUT.name}) contains all fitted checkpoints, frozen thresholds, predictions, diagnostics, execution records and 18 PNG/PDF pairs. See [commands](../../flood-quantum-dataset/outputs/{OUT.name}/commands.txt) and [output checksums](../../flood-quantum-dataset/outputs/{OUT.name}/SHA256SUMS).
""".replace('(./EXP-016_PROPOSED.md)',f'(../../flood-quantum-dataset/outputs/{OUT.name}/EXP-016_PROPOSED.md)').replace(
'(./HARDWARE_PROPOSED.md)',f'(../../flood-quantum-dataset/outputs/{OUT.name}/HARDWARE_PROPOSED.md)'))
destination=R/'results/EXP-015C.md'
with destination.open('x') as file:file.write('\n\n'.join(sections))
log=R/'EXPERIMENT_LOG.md'
body=log.read_text();marker='## Run record template'
assert body.count(marker)==1 and '## EXP-015C —' not in body
entry=f"""## EXP-015C — Matched entangled Region8/16 scaling

- Verified 42 K64 classical reference arms and trained six matched E0 fits with 3,072,000 optimizer statevectors. Sealed 108 new cutoffs before held-out observables and audited 300 metric rows.
- R16 minus R8 macro ROC-AUC was {first.roc_auc:+.5f} for M4 and {diff['H8 scale']:+.5f} for standardized H8. {int(SC.passed.sum())}/5 practical screens passed.
- Prepared EXP-016 structured simulation and later shot/hardware proposals. Neither was executed. See [EXP-015C](results/EXP-015C.md).

"""
log.write_text(body.replace(marker,entry+marker))
