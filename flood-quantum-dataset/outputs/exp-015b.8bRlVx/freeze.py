from pathlib import Path
import json
o=Path(__file__).resolve().parent
def read(x):return json.loads(x.read_text())
a=read(o.parent/'exp-013a.Us5QKi/config.json')
c=read(o.parent/'exp-009f.udq3Z3/config.json')['classical']
cfg=dict(experiment='EXP-015B',cohort='exp-015a.H39rYi/cohorts/K64',grids={8:[4,2],16:[4,4],32:[8,4],64:[8,8]},
         folds={2:'Ghana',3:'India',4:'Cambodia'},seed=7,archive_classical=c,adam=a['A'],monitor=a['monitor'],
         readouts=a['readouts'],readout_options={'solver':'lbfgs','max_iter':2000,'C':1,'fit_intercept':True},
         initialization='Archived Region8 step-0 draw and axes, generalized to shape (3,N,3) with RandomState(7) for other N. Identical archived Region8 minibatch row stream across N.',
         basis=a['basis'],capacity='B1=91, B2=3N+E+1, B3=10N+E+1; nearest positive integer width with smaller tie; identical widths deduplicated',
         threshold=a['threshold'],metrics=a['metrics'],principal=['C4','C6','A-M2','A-M4','T2'],
         secondary=[['C1','C2'],['C3','C4'],['C6','C4'],['A-M2','A-M4'],['A-M3','A-M4'],['T1','T2'],['A-M2','T1'],['A-M4','T2'],['A-M4','C6'],['T2','C6'],['C6','B1'],['C6','B2'],['C6','B3']],
         screen={'roc':.005,'wins':2,'worst':-.02,'pr':-.01,'f1':-.02,'log_loss':.02,'brier':.01},
         timing='Ghana fixed training minibatch of 256, single worker and numerical thread, 3 warmups, 12 repeats, full transform from frozen standardized X')
(o/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
