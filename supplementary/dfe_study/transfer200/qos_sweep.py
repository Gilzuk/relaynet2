from teacher import *
if __name__=='__main__':
 start=time.time()
 with s.Pool(8) as pool:
  for case in ['slow','jump','ETU','fixed','fast']:
   path=f'qos_{case}.npz'
   if Path(path).exists():continue
   mask0=(bins[:-1]>=4096)&(~mask(True)[bins[:-1]])
   sel=np.diff(bins)[mask0].sum()
   assert sel==13632
   def count(z):return z[:,:,mask0,1].sum(2)
   series=[]
   for n in [0,5,10,15,20,25]:
    if n==10:
     z=np.load(f'teacher_{case}.npz')['counts'][:,1]
     np.testing.assert_array_equal(z[0],run_one((case,0,n,True))[0])
    else:z=np.array(pool.map(run_one,[(case,b,n,True) for b in range(200)],chunksize=2),dtype=np.uint16)[:,0]
    series.append(count(z))
    print(case,n,round(time.time()-start,1),np.mean(series[-1],0)/sel,flush=True)
   np.savez_compressed(path,errors=np.array(series,dtype=np.uint16),snrs=[0,5,10,15,20,25],bits=sel,methods=methods)
