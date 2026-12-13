"""Diagnose threshold flips and weak-order changes by independent archived-feature rescoring."""
import replay016a3 as exp

def class_decision(p, i, threshold):
    return int((p >= threshold)[i])

def run():
    flips, rankings, baseline_checks = [],[],[]
    for f,n,role in exp.ARCHIVE_JOBS:
        directory=exp.OUT/'exact'/f'outer-{f:02d}'/f'R{n}'/role
        path=directory/'audit.json'
        if not path.exists():
            continue
        audit=exp.json.loads(path.read_text())
        data,archived,cuts,models,targets,signature=exp.load_cohort(f,n,role)
        ids=data['manifest'].patch_id.to_numpy(dtype=str)
        x=data['X']; step=exp.CFG['batch_size']
        replay=exp.checked_batch(directory/'predictions.npz',exp.digest(dict(inputs=signature,method='exact')),ids)
        assert replay is not None
        independent=exp.scores(archived,models)
        for tag,(arch_p,arch_d) in targets.items():
            predicted=independent[tag]>=cuts[tag]
            baseline_checks.append(dict(event=exp.EVENTS[f],N=n,role=role,model=tag,
                                        archived_feature_score_max_difference=exp.stats(independent[tag]-arch_p)['max'],
                                        archived_feature_decision_disagreements=int((predicted!=arch_d).sum())))
        if not (audit['decisions'] or audit['ranks']):
            continue
        full=exp.scores(exp.values(x,replay['obs'],archived,0,len(x),n),models)
        pieces=[exp.scores({k:v[i:i+step] for k,v in archived.items()},models) for i in range(0,len(x),step)]
        chunked={tag:exp.np.concatenate([part[tag] for part in pieces]) for tag in cuts}
        row_map={key:i for i,key in enumerate(ids)}
        for row in audit['decisions']:
            k=row['model']; cut=cuts[k]; i=row_map[row['patch_id']]
            archived_score,archived_decision=targets[k]
            flips.append(dict(**row,archive_exactly_at_threshold=bool(archived_score[i]==cut),
                              recomputed_dense_full_probability=float(independent[k][i]),
                              recomputed_dense_chunked_probability=float(chunked[k][i]),
                              exact_mps_full_readout_probability=float(full[k][i]),
                              dense_full_decision=class_decision(independent[k],i,cut),
                              dense_chunked_decision=class_decision(chunked[k],i,cut),
                              mps_full_decision=class_decision(full[k],i,cut),
                              dense_chunking_alone_reproduces_flip=bool(class_decision(chunked[k],i,cut)!=archived_decision[i]),
                              mps_full_readout_also_flips=bool(class_decision(full[k],i,cut)!=archived_decision[i])))
        for row in audit['ranks']:
            k=row['model']
            q=targets[k][0]; p=replay[k]
            ranks=exp.changed_pairs(data['y'],p.astype(float),q)
            assert ranks==tuple(row[key] for key in ('changed_pairs','created_ties','broken_ties','cross_class_changed'))
            rankings.append(dict(**row,archived_unique_scores=int(len(exp.np.unique(q))),
                                 replay_unique_scores=int(len(exp.np.unique(p))),
                                 dense_chunking_changed_pairs=exp.changed_pairs(data['y'],chunked[k].astype(float),q)[0],
                                 mps_full_readout_changed_pairs=exp.changed_pairs(data['y'],full[k].astype(float),q)[0]))
    def table(name,rows):
        if not rows:rows=exp.pd.DataFrame(columns=['event','N','role','model','status'])
        exp.save_csv(exp.OUT/f'{name}.csv',rows)
    table('independent_archive_readout_audit',baseline_checks)
    table('threshold_root_cause',flips)
    table('rank_root_cause',rankings)
    summary=dict(cohorts=len(baseline_checks)//18,flip_count=len(flips),
                 exactly_at_archive_cutoff=sum(x['archive_exactly_at_threshold'] for x in flips),
                 dense_chunking_alone=sum(x['dense_chunking_alone_reproduces_flip'] for x in flips),
                 mps_full_readout_flips=sum(x['mps_full_readout_also_flips'] for x in flips),
                 rank_groups=len(rankings),dense_archive_score_max=max((x['archived_feature_score_max_difference'] for x in baseline_checks),default=0.))
    exp.save_json(exp.OUT/'threshold_investigation.json',summary)
    return summary

if __name__=='__main__':
    print(run())
