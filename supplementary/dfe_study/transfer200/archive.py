"""Lossless packing of raw error counts, indexed by case, seed, block and metric."""
from study import cases,Path,np
import pandas as pd
import sys
metrics=['ls_relay','ls_dest','pc_relay','pc_dest']
def read(snr):
    file=Path(f'counts_{snr}.csv')
    if file.exists() and 'pack' in sys.argv:
        df=pd.read_csv(file)
        assert len(df)==280000 and not df.duplicated(['case','seed','block']).any()
        assert set(df.case)==set(cases) and set(df.seed)==set(range(4101,4301)) and set(df.block)==set(range(200))
        assert all(df[m].dtype.kind=='i' for m in metrics) and df[metrics].min().min()>=0 and df[metrics].max().max()<=19790
        if snr==10:
            pd.testing.assert_frame_equal(df.query('seed<=4120').reset_index(drop=True),pd.read_csv('../transfer/counts.csv'))
        cube=np.stack([df[df.case==c].sort_values(['seed','block'])[metrics].to_numpy().reshape(200,200,4) for c in cases]).astype('uint16')
        for i in range(2):
            np.savez_compressed(f'errors_{snr}_{i}.npz',counts=cube[:,100*i:100*i+100],cases=cases,metrics=metrics,seeds=np.arange(4101+100*i,4201+100*i),blocks=np.arange(200),bits=19790,snr=snr)
    out=np.concatenate([np.load(f'errors_{snr}_{i}.npz')['counts'] for i in range(2)],axis=1)
    if file.exists() and 'pack' in sys.argv: assert np.array_equal(out,cube)
    assert out.shape==(7,200,200,4)
    return out
if __name__=='__main__':
    for snr in map(int,sys.argv[2:]):
        read(snr)
    if Path('models/4300.npz').exists():
        data=[np.load(f'models/{s}.npz') for s in range(4101,4301)]
        np.savez_compressed('fits.npz',seeds=np.arange(4101,4301),**{k:np.stack([d[k] for d in data]) for k in ['ls','U','V']})
