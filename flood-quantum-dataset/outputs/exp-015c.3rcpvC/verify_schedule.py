"""Replay archived Region8 draws, effective schedule, and a synthetic SPSA step."""
from dense015c import *
from dataclasses import replace
sim=old.p.model('E0')
base=engine.base
t0=init(8);sim.theta=t0.copy()
tr=old.load(2,8,'train')
with np.load(OUT/'stream_R8.npz') as rr:
    positions=rr['batches'];deltas=rr['deltas']
rnd=np.random.RandomState(7)
rnd.uniform(-.05,.05,t0.shape)
for j in range(1,1001):
    ix=rnd.choice(4000,256,replace=False)
    st=rnd.get_state()
    draw=rnd.choice([-1.,1.],size=t0.shape).astype(np.float32)
    np.testing.assert_array_equal(positions[j-1],ix)
    np.testing.assert_array_equal(deltas[j-1],draw)
    if j in (1,120,121,122,1000):
        a_t,c_t=old.p.e.shared.radians(j)
        np.testing.assert_allclose(schedule(j),(a_t,c_t),atol=1e-16,rtol=1e-13)
        np.random.set_state(st)
        sim.theta=t0.copy()
        loss,grad=base.spsa_step(sim,tr['X'][ix],tr['y'][ix],a=.15 if j<=121 else a_t*(j+1)**.602,c=.07,t=j)
        theta,l,g=Dense(8).update(tr['X'][ix],tr['y'][ix],t0,draw,j)
        np.testing.assert_array_equal(theta,sim.theta)
        np.testing.assert_allclose([l,g],[loss,grad],rtol=0,atol=2e-7)
print('Verified all 1,000 archived Region8 minibatches/draws and reference SPSA updates at steps 1,120,121,122,1000.')
