from diagnose import *
fn=[]
for which in ('history','update'):
 code=Path('residual.cpp').read_text().replace('int*stats){','int*stats,const double*base){')
 if which=='history':code=code.replace('?.5:.05)*((t<P?pil[t]:d[t])','?.5:.05)*((t<P?pil[t]:base[t])')
 else:code=code.replace('pil[i]:d[i]','pil[i]:base[i]')
 assert 'base[' in code
 Path(which+'.cpp').write_text(code)
 subprocess.run(['g++','-O3','-march=native','-fPIC','-shared',which+'.cpp','-o',which+'.so'],check=True)
 op=ct.CDLL('./'+which+'.so').detect;op.argtypes=shadow.argtypes;fn.append(op)
def one_split(b):
 g=np.random.default_rng([917521,b]);x=g.choice([-1.,1.],n);pil=x[:P].copy()
 noise=(g.normal(size=n)+1j*g.normal(size=n))/np.sqrt(2)*10**(-14/20)
 out=[]
 for hz in (5,20,70):
  H=pair(b,120,60,hz)[0];y=link(x,H,noise,1.2)
  base=rx(y,pil,0)[0];row=[b,hz]
  for op in fn:
   d=np.empty(n);s=np.zeros(32,np.int32)
   op(n,P,y.ctypes.data,pil.ctypes.data,2,d.ctypes.data,s.ctypes.data,base.ctypes.data)
   row.append((d[P:]!=x[P:]).sum())
  out.append(row)
 return out
if __name__=='__main__':
 with mp.Pool(5) as pool:v=[row for j in pool.map(one_split,range(20000,20200)) for row in j]
 h=pd.DataFrame(v,columns='trial hz history_only update_only'.split()).merge(pd.read_csv('diagnostics.csv').query("part=='data'"),on=['trial','hz'])
 h=h[['trial','hz','base','isolated','history_only','update_only','full']]
 print(h.groupby('hz').sum());h.to_csv('split.csv',index=False)
