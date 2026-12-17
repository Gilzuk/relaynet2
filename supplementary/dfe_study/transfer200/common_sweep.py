"""Extend nominal lag-five Viterbi to every block of the reference SNR sweep."""
from nonlinear_viterbi import s,init,validate,project,decode,mid,subprocess,np
import pandas as pd
def run(args):
 n,b=args
 x,_,y,_=s.channel(np.random.default_rng(25100000+b),20000,n)
 a=decode(project(y),mid,5)
 return np.count_nonzero(a[205:-5]*a[204:-6]!=x[205:-5])
if __name__=='__main__':
 subprocess.run(['g++','-O3','-march=native','-shared','-fPIC','nonlinear_viterbi.cpp','-o','trellis.so'],check=True)
 init();validate()
 raw={}
 with s.Pool(8,initializer=init) as pool:
  for row in pd.read_csv('BER_bounds.csv').itertuples():
   n=int(row.snr_db)
   z=np.array(pool.map(run,[(n,b) for b in range(row.blocks)],chunksize=20),dtype=np.uint16)
   if n in (0,5,10,20):
    old=np.load(f'csi_{n}.npz')
    np.testing.assert_array_equal(z[:200],old['counts'][:,list(old['modes']).index('nominal_5'),0])
   raw[str(n)]=z
   print(n,z.sum(),z.mean()/19790,flush=True)
 np.savez_compressed('nominal_sweep.npz',**raw)
