from run import *
from pathlib import Path
import subprocess
src=Path('residual.cpp').read_text().replace('int*stats){','int*stats,double*buf){').replace('d[t]=f>=0?1:-1;', 'buf[t]=q;buf[t+n]=f;d[t]=q>=0?1:-1;')
Path('shadow.cpp').write_text(src)
subprocess.run('g++ -O3 -march=native -fPIC -shared shadow.cpp -o shadow.so'.split(),check=True)
shadow=ct.CDLL('./shadow.so').detect
shadow.argtypes=[I,I,V,V,I,V,V,V]
def diag(b):
 g=np.random.default_rng([917521,b]);x=g.choice([-1.,1.],n);pil=x[:P].copy()
 noise=(g.normal(size=n)+1j*g.normal(size=n))/np.sqrt(2)*10**(-14/20)
 out=[]
 for hz in (5,20,70):
  H=pair(b,120,60,hz)[0];y=link(x,H,noise,1.2)
  d=np.empty(n);s=np.zeros(32,np.int32);buf=np.zeros((2,n))
  active=shadow(n,P,y.ctypes.data,pil.ctypes.data,2,d.ctypes.data,s.ctypes.data,buf.ctypes.data)
  assert np.array_equal(d,rx(y,pil,0)[0])
  q,f=buf;corrected=np.where(f>=0,1,-1)
  nn=rx(y,pil,2)[0]
  for name,sl in [('pilot',slice(1024,P)),('data',slice(P,n)),('first',slice(P,P+3976)),('last',slice(n-3976,n))]:
   a=d[sl]!=x[sl];z=corrected[sl]!=x[sl];full=nn[sl]!=x[sl]
   out.append([b,hz,name,len(a),a.sum(),(a&~z).sum(),(~a&z).sum(),z.sum(),full.sum(),(full.sum()-z.sum()),((q[sl]-x[sl])**2).mean(),((f[sl]-x[sl])**2).mean(),(abs(q[sl])<.5).sum(),(a&(abs(q[sl])<.5)).sum()])
 return out
if __name__=='__main__':
 with mp.Pool(5) as pool:v=[row for j in pool.map(diag,range(20000,20200)) for row in j]
 h=pd.DataFrame(v,columns='trial hz part count base fixes harms isolated full feedback mse_before mse_after gate eligible_errors'.split())
 a=pd.read_csv('trials.csv').query('length==120 and A==1.2 and snr==14').pivot(index=['trial','hz'],columns='method',values='relay')
 u=h.query("part=='data'").set_index(['trial','hz']).sort_index()
 assert (u.base==a.DFE).all() and (u.full==a.NN4).all()
 h.to_csv('diagnostics.csv',index=False)
 t=h.groupby(['part','hz']).sum().drop(columns='trial')
 t[['mse_before','mse_after']]/=200
 t.to_csv('diagnostics_summary.csv');print(t.to_string())
