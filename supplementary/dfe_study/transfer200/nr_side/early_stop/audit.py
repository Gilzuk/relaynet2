from generate import *
def audit(b):
 g=np.random.default_rng([9261,b]);u=g.integers(2,size=A);bits=encode(u)
 pilots=[qpsk(g.integers(2,size=384)).reshape(2,96) for i in range(2)]
 masks=[nr.nrPRBS(12345+i,G).astype(int) for i in range(2)]
 x=[grid(bits,p,m) for p,m in zip(pilots,masks)]
 rows=[]
 for scs,fc in [(30,3.5e9),(120,28e9)]:
  for snr in [5,14]:
   y=link(x[0],scs,fc,snr,[6789,b],True)
   d=link(x[1],scs,fc,snr,[7789,b],False)
   dest=run(metric(d,pilots[1],snr,masks[1],False),u)[-1]
   for nn in [0,1]:
    v=run(metric(y,pilots[0],snr,masks[0],nn),u)[-1]
    assert not (v[4] and v[1])
    rows.append([b,scs,snr,nn,v[1],int(v[1]>0 or dest[1]>0)])
 return rows
if __name__=='__main__':
 with mp.Pool(3) as pool: a=[r for batch in pool.map(audit,range(200)) for r in batch]
 d=pd.DataFrame(a,columns='trial scs snr neural corrected_errors corrected_fail'.split()).merge(pd.read_csv('nr_trials.csv'),on=['trial','scs','snr','neural'],validate='one_to_one')
 d.groupby(['scs','snr','neural'])[['errors','corrected_errors','end_fail','corrected_fail']].sum().to_csv('audit.csv')
 print(open('audit.csv').read())
