"""Replay one full block per cell with a direct phase sum and tabulated feedback histories."""
from tracking import mo,st,track,np
import pandas as pd
from pathlib import Path
F=pd.read_csv('tracking_counts.csv.gz').set_index(['profile','Hz','block','seed'])
R=pd.read_csv('refit_counts.csv.gz').set_index(['profile','Hz','block','seed'])
assert len(set(Path(f'tracked_models/{k}.npz').read_bytes() for k in range(20)))==20
for j,(name,f,x,y,n,h) in enumerate(mo.draws(1000000)):
    val=np.convolve(y**2,np.ones(128))[:len(y)]
    phase=.5*np.unwrap(np.angle(val))
    assert np.max(abs(np.exp(1j*phase)-np.exp(1j*track(y))))<1e-8
    assert np.array_equal(track(y[:1234]),track(y)[:1234])
    def count(bits):
        return [np.count_nonzero(bits!=x[mo.sl]),np.count_nonzero(np.sign(bits+n[mo.sl])!=x[mo.sl])]
    pairs=np.array([[-1,-1],[-1,1],[1,-1],[1,1]])
    def scores(model,c):
        with np.load(model) as m:
            ls,U,V=[m[k].astype(float) for k in ['ls','U','V']]
        a=np.tanh((c@U[:11])[:,None,:]+(pairs@U[11:])[None,:,:])@V[:,0]
        b=(c@ls[:11])[:,None]+pairs@ls[11:]
        result=[]
        for score in [b,a]:
            state=3; bits=[]
            for row in score:
                cur=int(row[state]>=0)
                bits.append(1 if cur==state//2 else -1)
                state=2*cur+state//2
            result+=count(np.array(bits[200:]))
        return result
    z=(y*np.exp(-1j*phase)).real
    raw=count(np.sign(z[mo.sl]*z[204:-6]))
    c=np.lib.stride_tricks.sliding_window_view(z,11)
    fixed=np.lib.stride_tricks.sliding_window_view((y*np.exp(-.5j*np.angle(np.sum(y[:20]**2)))).real,11)
    a='models/'+str(j+4101)+'.npz'
    assert (F.loc[name,f,0,j+4101].values[2:]==scores(a,fixed)+scores(a,c)).all()
    assert (R.loc[name,f,0,j].values==raw+scores(f'tracked_models/{j}.npz',c)).all()
for frame in [F,R]:
    p=.5*(1-np.sqrt(10/11))
    v=frame.groupby(level=[0,1]).mean().values/19790
    assert np.max(abs(p+(1-2*p)*v[:,::2]-v[:,1::2]))<.001
print('Model, tracker, replay and hop checks passed.')
