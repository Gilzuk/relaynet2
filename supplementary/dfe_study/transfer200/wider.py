from service import *
if __name__=='__main__':
 modes.update(wide8=(108,W),wide16=(116,W))
 with s.Pool(8) as pool:
  for name in ['TDL-C','Echo64']:
   z=np.array(pool.map(trial,[(name,b,14,4096,['wide8','wide16']) for b in range(200)],chunksize=2))
   np.savez_compressed(f'wide_{name}.npz',counts=z)
   print(name,z[:,:,0].mean(0)/7600,flush=True)
