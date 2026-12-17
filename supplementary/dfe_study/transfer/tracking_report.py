"""Summarize paired test outcomes, conditional on the chosen channel profiles."""
import study
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def summarize(stem,rngseed):
    data=pd.read_csv(stem+'_counts.csv.gz')
    assert len(data)==36000
    keys=['profile','Hz','seed','block']
    assert not data.duplicated(keys).any()
    raw=data.set_index(keys).sort_index()/19790.
    rng=np.random.default_rng(rngseed)
    P=rng.multinomial(20,np.full(20,.05),size=10000)/20
    Q=rng.multinomial(200,np.full(200,.005),size=10000)/200
    rows=[]
    for (profile,hz),t in raw.groupby(level=[0,1]):
        t=t.droplevel([0,1])
        row=dict(profile=profile,Hz=hz,**t.mean().to_dict())
        contrasts=[('tls','ls'),('tpc','pc'),('tpc','tls'),('tpc','diff'),('tls','diff')]
        if stem=='refit':
            t['diff_d']=np.tile(fixed.loc[profile,hz].diff_d.unstack().iloc[0].values,20)
            contrasts=[('rpc','rls'),('rpc','diff'),('rls','diff'),('raw','diff'),('rpc','raw')]
        for a,b in contrasts:
            v=(t[a+'_d']-t[b+'_d']).unstack().values
            assert v.shape==(20,200) and np.isfinite(v).all()
            k=a+'_'+b
            row[k]=v.mean()
            row[k+'_lo'],row[k+'_hi']=np.quantile(((P@v)*Q).sum(1),[.025,.975])
        rows.append(row)
    report=pd.DataFrame(rows).set_index(['profile','Hz'])
    report.to_csv(stem+'_results.csv')
    print(report.filter(regex='_d$').round(5))
    return raw,report

fixed,F=summarize('tracking',77234)
trained,R=summarize('refit',77235)
d=F.join(R)
def interval(row,name):
    return f"${row[name]:+.6f}$ [${row[name+'_lo']:+.6f}$, ${row[name+'_hi']:+.6f}$]"
lines=[];delts=[]
for (profile,hz),row in d.iterrows():
    cols=['ls_d','pc_d','tls_d','tpc_d','rls_d','rpc_d','raw_d','diff_d']
    lines.append(f'{profile} & {hz} & '+' & '.join(f'{row[k]:.4f}' for k in cols)+r'\\')
    delts.append(f'{profile} & {hz} & '+' & '.join(interval(row,k) for k in ['tls_ls','tpc_pc','rpc_rls','rpc_diff'])+r'\\')
for n,r in [('tracking_rows',lines),('tracking_delta',delts)]:
    open(n+'.tex','w').write('\n'.join(r)+'\n')
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,3,figsize=(7.1,2.86),sharey=True)
for ax,p in zip(axes,['EPA','EVA','ETU']):
    for key,label,color,ls,m in [
        ('pc_d','Learned, one estimate','#8d97a6','--','o'),
        ('tpc_d','Learned, tracking','#16649b','-','s'),
        ('rpc_d','Learned, tracking + refit','#008065','-','o'),
        ('rls_d','LS, tracking + refit','#c05616','--','^'),
        ('raw_d','Tracked slicer','#804293','--','+'),
        ('diff_d','Differential','#262931',':','x')]:
        ax.plot(range(3),d.loc[p][key],ls=ls,color=color,marker=m,ms=4.5,lw=1.25,label=label,mfc='white' if key=='rls_d' else color)
    ax.set_xticks(range(3),[5,70,300]); ax.set_xlim(-.14,2.14)
    ax.set_title(p,fontsize=9)
    ax.set_xlabel('Maximum Doppler (Hz)')
    ax.grid(axis='y',alpha=.22)
axes[0].set_ylabel('Destination BER')
fig.subplots_adjust(bottom=.34,left=.087,right=.985,top=.89,wspace=.13)
fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False,fontsize=7.3)
fig.savefig('phase_tracking.pdf',metadata={'CreationDate':None})
fig.savefig('phase_tracking.png',dpi=230)
