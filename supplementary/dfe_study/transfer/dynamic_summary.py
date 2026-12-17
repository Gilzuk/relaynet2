import study
import pandas as pd
import numpy as np
from scipy.special import j0
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def report(name,keys,levels,speeds,seed):
    data=pd.read_csv(name+'_counts.csv.gz')
    assert len(data)==len(levels)*len(speeds)*4000
    assert not data.duplicated(keys+['seed','block']).any()
    raw=data.set_index(keys+['seed','block']).sort_index()/19790.
    rng=np.random.default_rng(seed)
    P=rng.multinomial(20,np.full(20,.05),size=10000)/20
    Q=rng.multinomial(200,np.full(200,.005),size=10000)/200
    def ci(v):
        return np.quantile(((P@v)*Q).sum(1),[.025,.975])
    rows=[];tex=[]
    for level in levels:
        for speed in speeds:
            frame=raw.loc[level,speed]
            v=(frame.pc_d-frame.ls_d).unstack().to_numpy()
            assert v.shape==(20,200)
            if speed==speeds[0]: ref=v
            ls,pc,control=frame.mean().values[1::2]
            lo,hi=ci(v)
            rows.append([level,speed,*frame.mean(),v.mean(),lo,hi,(v-ref).mean(),*ci(v-ref),int(sum(v.mean(1)<0))])
            tex.append(f'{level} & {speed or "Static"} & {ls:.4f} & {pc:.4f} & {control:.4f} & ${v.mean():+.4f}$ & [${lo:+.4f}$, ${hi:+.4f}$] '+r'\\')
    res=pd.DataFrame(rows,columns=keys+list(raw.columns)+['delta','lo','hi','interaction','int_lo','int_hi','wins'])
    p=(1-np.sqrt(10/11))/2
    assert np.max(abs(res.iloc[:,3:8:2].values-p-(1-2*p)*res.iloc[:,2:8:2].values))<.001
    print(res.iloc[:,[0,1,3,5,7,8,9,10,11,12,13]].round(5).to_string(index=False))
    res.to_csv(name+'_summary.csv',index=False)
    open(name+'_rows.tex','w').write('\n'.join(tex)+'\n')
    return res

mem=report('memory',['L','T'],[3,5,7],[0,1000,50,2],77232)
mob=report('mobility',['profile','Hz'],['EPA','EVA','ETU'],[5,70,300],77233)
val=pd.read_csv('correlation.csv').groupby('Hz').mean().drop(columns='block')
print(val)
expected=j0(2*np.pi*val.index.values[:,None]*np.array([0,500,2000,10000])[None,:]/1e6)
print('expected',expected,'max error',np.max(abs(val.values-expected)))

blue='#125c85'; red='#b64820'; gray='#404451'
fig,axes=plt.subplots(2,3,figsize=(7.12,4.30),layout='constrained')
for row,(data,key,labels,control) in enumerate([(mem,'L',['Static','1000','50','2'],'full_d'),(mob,'profile',['5','70','300'],'diff_d')]):
    for i,k in enumerate(data[key].unique()):
        a=axes[row,i]
        g=data[data[key]==k]
        for col,c,s,mark,lab in [('pc_d',blue,'-','o','Learned DFE'),('ls_d',red,'--','s','LS-DFE'),(control,gray,':','^','Full feedback' if not row else 'Differential')]:
            a.plot(np.arange(len(g)),g[col],s,marker=mark,color=c,lw=1.3,ms=4,markerfacecolor='white' if col=='ls_d' else c,label=lab)
        a.set_xticks(np.arange(len(g)),labels)
        a.set_title(f'{k} taps' if not row else k,fontsize=9)
        a.set_ylim((.023,.094) if not row else (.045,.35))
        if i==0:
            a.set_ylabel('Destination BER')
            a.legend(fontsize=6.5,frameon=False,loc='upper left')
        a.tick_params(labelsize=7)
        a.set_xlabel('Latent time scale (symbols)' if not row else 'Maximum Doppler (Hz)')
        a.grid(axis='y',alpha=.24)
fig.savefig('dynamics.pdf',metadata={'CreationDate':None})
fig.savefig('dynamics.png',dpi=220)
