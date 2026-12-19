from small_train import *
from archive import read
import pandas as pd,matplotlib.pyplot as plt
cases=['LS','H1','H2','H4','H8','H12','MLP4']
grid=list(range(11))+[12,14,16,18,20]
def reference(n):
 if n in (0,5,10,20):return read(n)[0]
 if n>10:
  f=np.load(f'extended_{n}.npz')
  return f['base'][:,:200].astype(np.int32)+f['delta'][:,:200]
 return np.load(f'reference_{n}.npz')['counts']
def sample(n):
 ref=reference(n)
 z={'LS':ref[:,:,:2],'H12':ref[:,:,2:]}
 for (h,d),label in zip(sizes,['H1','H2','H4','H8','MLP4']):
  z[label]=np.load(f'width_{d}_{h}.npz')[str(n)]
 return z
def main():
 rows=[];ci=[]
 for n in grid:
  rng=np.random.default_rng(11827+n)
  F,B=rng.multinomial(200,np.ones(200)/200,(2,10000))/200
  z=sample(n);p=.5*(1-np.sqrt(1/(1+10**(-n/10))))
  for label,mults in zip(cases,[16,16,31,59,115,171,51]):
   v=z[label].astype(float)/19790
   diff=v[:,:,1]-z['LS'][:,:,1].astype(float)/19790
   lo,hi=np.quantile(((F@diff)*B).sum(1),[.025,.975])
   rows.append([n,label,mults,*v.mean((0,1)),p+(1-2*p)*v[:,:,0].mean(),diff.mean(),lo,hi,(diff.mean(1)<0).sum()])
  if n==10:
   for k,l in [('H2','H12'),('H4','H12'),('H8','H12'),('H4','MLP4'),('H2','H4')]:
    u=(z[k].astype(float)-z[l])/19790
    for j,key in enumerate(['relay','destination']):
     d=u[:,:,j]
     ci.append([k,l,key,d.mean(),*np.quantile(((F@d)*B).sum(1),[.025,.975])])
 df=pd.DataFrame(rows,columns='snr receiver mult relay dest integrated delta_ls lo hi wins'.split())
 df.to_csv('small_summary.csv',index=False)
 cd=pd.DataFrame(ci,columns='first second location delta lo hi'.split());cd.to_csv('small_pairs.csv',index=False)
 print(df[df.snr==10].round(7).to_string(index=False));print(cd.round(7).to_string(index=False))
 plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
 fig,(a,b)=plt.subplots(1,2,figsize=(7.15,2.95),gridspec_kw={'width_ratios':[1.25,1]})
 p=df.pivot(index='snr',columns='receiver',values='integrated')
 q=df[df.snr==10].set_index('receiver')
 cols=['#353f52','#858688','#b45713','#00816d','#7949a7','#1254b4','#c23451']
 for key,col,m in zip(cases,cols,'xo^sDvP'):
  if key!='LS':a.plot(p.index,100*(1-p[key]/p.LS),color=col,lw=1.2,marker=m,ms=3.4,label=key,ls='--' if key in ['H1','MLP4'] else '-')
  r=q.loc[key]
  b.scatter(r.mult,1000*r.delta_ls,color=col,s=24,marker=m)
  b.plot([r.mult]*2,[1000*r.lo,1000*r.hi],color=col,lw=1)
  b.annotate(key,(r.mult,r.delta_ls*1000),xytext=(5,2),textcoords='offset points',fontsize=7,color=col)
 for ax in (a,b):
  ax.axhline(0,lw=.8,color='#353f52',ls=':');ax.grid(axis='y',alpha=.2)
 a.set_xlabel('Nominal SNR per hop (dB)');a.set_xticks(np.arange(0,21,2))
 a.set_title('(a)  Destination BER reduction vs. LS (%)',loc='left',fontsize=8,weight='bold')
 b.set_xlabel('Real multiplications per symbol');b.set_xlim(0,204)
 b.set_title('(b)  BER difference vs. LS at 10 dB (×10⁻³)',loc='left',fontsize=8,weight='bold')
 fig.legend(*a.get_legend_handles_labels(),loc='lower center',ncol=6,frameon=False,fontsize=7.4)
 fig.subplots_adjust(left=.075,right=.99,top=.87,bottom=.30,wspace=.24)
 fig.savefig('small.pdf');fig.savefig('small.png',dpi=250)
if __name__=='__main__':main()
