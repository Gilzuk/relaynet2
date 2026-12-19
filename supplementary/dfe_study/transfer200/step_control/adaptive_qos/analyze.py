import sys
import pandas as pd,numpy as np
n=20000;B=15904
repeat='repeat' in sys.argv
prefix='repeat_' if repeat else ''
d=pd.read_csv('repeat.csv' if repeat else 'trials.csv')
assert len(d)==(2000*7 if repeat else 3400*11)
assert (d.skipped+d.gates<=B).all() and (d.zero<=d.gates).all()
# count real operations. Compute normalization energy only on updates.
d['work']=279*n-186*d.skipped-94*d.zero
for name,g in d.groupby('method'):
 extra=0
 if name=='Event':extra=9*n+47*g.gates
 elif name!='Fixed':
  extra=7*n+4*B
  if name.startswith('NN'):extra+=5*n+4*(B-g.skipped)+47*g.gates
  if name.startswith('Margin'):extra+=5*(B-g.skipped)+3*g.gates
 d.loc[g.index,'work']+=extra
d['roll']=d.work-87*n+92*d.skipped
d['cost']=d.work/(B-d.dest).clip(lower=1)
rows=[];comparisons=[];rng=np.random.default_rng(501)
for tag,a in d.groupby('tag'):
 p=a.pivot(index='trial',columns='method',values='dest')
 assert not p.isna().any().any()
 count=len(p)
 w=rng.multinomial(count,np.full(count,1/count),10000)/count
 def cost(h):return h.work.sum()/(B*len(h)-h.dest.sum())
 fixed=cost(a[a.method=='Fixed'])
 def roll(h):return h['roll'].sum()/(B*len(h)-h.dest.sum())
 rf=roll(a[a.method=='Fixed'])
 for m,h in a.groupby('method'):
  rows.append([tag,m,count,h.relay.sum()/(count*B),h.dest.sum()/(count*B),100*(h.dest<=B*.001).mean(),100*(h.dest<=B*.01).mean(),h.skipped.mean()/B,h.gates.mean()/B,h.alert.mean()/B,cost(h),100*(1-cost(h)/fixed),h.post.mean()/512,roll(h),100*(1-roll(h)/rf)])
  if m.startswith('NN') or m.startswith('Skip') or m.startswith('Margin'):
   for ref in (['Fixed','Event','Margin-'+m.split('-')[1],'Skip-'+m.split('-')[1]] if m.startswith('NN') else ['Fixed']):
    if ref not in p:continue
    delta=(p[m]-p[ref]).values/B
    comparisons.append([tag,m,ref,100*(1-p[m].sum()/p[ref].sum()),delta.mean(),*np.quantile(w@delta,[.025,.975]),sum(delta<0),sum(delta==0),sum(delta>0)])
s=pd.DataFrame(rows,columns='tag method blocks relay_BER dest_BER pass_001_pct pass_01_pct skip gate alert cost savings_pct post_BER rolling_cost rolling_savings_pct'.split())
c=pd.DataFrame(comparisons,columns='tag method ref improvement_pct delta low high wins ties losses'.split())
s.to_csv(prefix+'summary.csv',index=False);c.to_csv(prefix+'paired.csv',index=False)
print(s.query('tag=="Strong"').round(6).to_string(index=False))
print(c.query('tag=="Strong" and ref=="Fixed"').round(7).to_string(index=False))
print(s.pivot(index='tag',columns='method',values='dest_BER').round(6).to_string())
