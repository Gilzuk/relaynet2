from partial_csi import np,dbs,lengths
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,NullLocator
rng=np.random.default_rng(431678)
W=rng.multinomial(200,np.ones(200)/200,size=10000)/200
B=rng.multinomial(200,np.ones(200)/200,size=10000)/200
rows=[]
for key in (0,5,10,20,'fresh'):
 d=np.load(f'csi_{key}.npz')
 a=d['counts'].astype(float)
 assert np.all(a[:,:,3]==a[:,:,0]+a[:,:,1]-2*a[:,:,2])
 f=key=='fresh'
 cas=np.load(f'cascade_{key}.npz')
 learned=cas['counts'][:,:,1,3].astype(float)/19790
 assert np.array_equal(d['block_ids'],cas['block_ids'].ravel() if f else cas['blocks'])
 base=(W@learned*B).sum(1)
 for i,name in enumerate(d['modes']):
    x=a[:,i,3]/19790
    if f:
        v=W@(x.reshape(200,200)-learned).mean(1)
        samp=W@x.reshape(200,200).mean(1)
    else:
        samp=B@x
        v=samp-base
    mse=d['squared_error'][:,i].astype(float)
    tap=mse[:,:2].mean()
    L=int(name[5:]) if name.startswith('pilot') else 0
    rows.append([key,int(d['snr']),name,len(x),int(a[:,i,3].sum()),L,100*(2*(L+2))/(39995+2*(L+2)) if L else 0,
                 10*np.log10(tap) if tap else np.nan,np.rad2deg(np.sqrt(mse[:,2:].mean())),*a[:,i].mean(0)/19790,
                 *np.quantile(samp,[.025,.975]),learned.mean(),x.mean()-learned.mean(),*np.quantile(v,[.025,.975])])
df=pd.DataFrame(rows,columns='sample snr_db mode blocks errors pilots_per_hop extra_airtime_pct tap_nmse_db phase_rms_mod_pi_deg hop1 hop2 joint destination lo hi learned_dest delta delta_lo delta_hi'.split())
df.loc[df.errors==0,['lo','hi']]=np.nan
df.to_csv('partial_csi.csv',index=False)
t=df[df.snr_db==10].set_index('mode')
print(t[['destination','delta_lo','delta_hi','tap_nmse_db','phase_rms_mod_pi_deg']].round(6).to_string())
print(df.tail(3)[['mode','errors','destination','delta_lo','delta_hi']].to_string(index=False))
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#8494a1','text.color':'#192d49'})
fig,axes=plt.subplots(1,3,figsize=(7.14,2.76))
fig.subplots_adjust(left=.078,right=.99,wspace=.32,top=.86,bottom=.33)
for ax,title,keys,labels,xlab in zip(axes,['(a)  Tap errors','(b)  Phase errors','(c)  Joint estimation'],
    [['blind'+str(i) for i in dbs],['exact_5','phase5','phase10','phase20','phase30'],['pilot'+str(i) for i in lengths]],
    [dbs,(0,5,10,20,30),lengths],['Tap NMSE (dB)','Phase error SD (degrees)','Pilot symbols per hop']):
    z=t.loc[keys]
    a=np.arange(len(keys))
    ax.axhline(t.learned_dest.iloc[0],color='#155db1',lw=1.3,ls='--',label='Learned DFE')
    ax.axhline(t.loc['nominal_5','destination'],color='#bb4e12',lw=1.2,ls=':',label='Nominal Viterbi')
    ax.fill_between(a,z.lo,z.hi,color='#08775c',alpha=.16,lw=0,label='95% interval')
    ax.plot(a,z.destination,'o-',lw=1.3,ms=3.4,color='#08775c',label='Imperfect CSI')
    ax.set_xticks(a,labels);ax.tick_params(labelsize=6.7,length=2);ax.grid(axis='y',alpha=.24)
    ax.set_title(title,loc='left',fontsize=8.5,weight='bold');ax.set_xlabel(xlab,fontsize=7.5)
    ax.set_yscale('log')
    ticks=[.01,.02,.05,.1,.2] if ax==axes[0] else ([.01,.02,.04,.08] if ax==axes[1] else [.01,.015,.02,.025])
    ax.set_yticks(ticks,[f'{r:g}' for r in ticks]);ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(.008,[.4,.13,.05][list(axes).index(ax)])
axes[0].set_ylabel('Destination BER')
h,l=axes[0].get_legend_handles_labels()
fig.legend([h[i] for i in (3,2,1,0)],[l[i] for i in (3,2,1,0)],ncol=4,frameon=False,loc='lower center',fontsize=7.6)
fig.savefig('partial_csi.pdf',metadata={'CreationDate':None})
fig.savefig('partial_csi.png',dpi=260)
