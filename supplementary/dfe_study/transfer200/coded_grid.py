import coded as c
from coded import np,s,time
if __name__=='__main__':
 c.w=c.fit()
 start=time.time()
 with s.Pool(8) as pool:
  for case in ['slow','ETU']:
   old=np.load(f'coded_{case}.npz')
   results=[]
   for n in range(8,21):
    if n in old['snrs']:z=old['counts'][list(old['snrs']).index(n)]
    else:z=np.array(pool.map(c.coded_trial,[(case,b,n) for b in range(200)],chunksize=2),dtype=np.uint16)
    results.append(z)
    print(case,n,round(time.time()-start,1),z[:,[0,3],1].mean(0)/7600,flush=True)
   np.savez_compressed(f'codedgrid_{case}.npz',counts=np.array(results),chains=c.chains,snrs=np.arange(8,21),weights=c.w,bits=7600,frames=c.frames)
