"""Reference-only extension, reusing archived fits, blocks, and paired noise."""
import study as s
from archive import read, np, metrics
import subprocess
from pathlib import Path

grid=list(range(11))+[12,14,16,18,20]
def job(arg):
    snr,b=arg
    s.SNR=snr
    return np.asarray([r[3:] for r in s.run_block(b)],dtype=np.uint16)

if __name__=='__main__':
    Path('models').mkdir(exist_ok=True)
    with np.load('fits.npz') as f:
        for i,seed in enumerate(f['seeds']):
            p=Path(f'models/{seed}.npz')
            if not p.exists(): np.savez(p,**{k:f[k][i] for k in ('ls','U','V')})
            with np.load(p) as m:
                for k in ('ls','U','V'): assert np.array_equal(m[k],f[k][i])
    originals={n:read(n)[0] for n in (0,5,10,20)}
    subprocess.run(['g++','-O3','-march=native','-ffast-math','-fPIC','-shared','score.cpp','-o','score.so'],check=True)
    s.cases=['reference']
    with s.Pool(8,initializer=s.setup) as pool:
        for n in grid:
            if n in originals:
                check=np.stack(pool.map(job,[(n,b) for b in (0,77,199)]),axis=1)
                assert np.array_equal(check,originals[n][:,[0,77,199]])
            else:
                z=np.stack(pool.map(job,[(n,b) for b in range(200)],chunksize=1),axis=1)
                assert z.shape==(200,200,4) and z.max()<=19790
                np.savez_compressed(f'reference_{n}.npz',counts=z,seeds=np.arange(4101,4301),blocks=np.arange(200),metrics=metrics,snr=n,bits=19790)
            print(n,flush=True)
