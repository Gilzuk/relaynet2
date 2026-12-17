"""Compare paired LS and learned DFEs with hard-forwarding lower bounds."""
from bounds_sweep import grid
from expand import budget,first
from archive import np,read,metrics,Path,pd
from theory import bounds
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

def cube(n):
    if n not in budget:
        if n in (0,5,10): return read(n)[0]
        return np.load(f'reference_{n}.npz')['counts']
    path=Path(f'extended_{n}.npz')
    if 'pack' in sys.argv:
        x=np.concatenate([np.load(f'part_{n}_{b}.npy') for b in range(0,budget[n],200)],axis=1)
        assert np.array_equal(x[:,:200],first(n))
        # Lossless integer deltas to the first pair collapse common second-hop errors.
        base=x[:1]
        delta=(x.astype(np.int32)-base).astype(np.int16)
        np.savez_compressed(path,base=base,delta=delta,seeds=np.arange(4101,4301),blocks=np.arange(budget[n]),snr=n,metrics=metrics,bits=19790)
    f=np.load(path)
    a=f['base'].astype(np.int32)+f['delta']
    if 'pack' in sys.argv: assert np.array_equal(a,x)
    return a

def paired_interval(v,n):
    # Zero columns are pooled into one multinomial category with their original mass.
    g=np.random.default_rng(912700+n)
    b=v.shape[1]
    a=v[:,np.any(v!=0,axis=0)].astype(float)
    samples=[]
    k=a.shape[1]
    mass=np.r_[np.ones(k),b-k]/b
    for _ in range(20):
        w=g.multinomial(200,np.ones(200)/200,size=500)
        z=g.multinomial(b,mass,size=500)[:,:k]
        samples.extend(((w@a)*z).sum(1)/(200*b*19790))
    return np.quantile(samples,[.025,.975])

def summarize():
    vals=bounds(grid)
    np.testing.assert_allclose(vals,bounds(grid,48),atol=1e-16,rtol=1e-9)
    rows=[]
    for n,(p,q,lower) in zip(grid,vals):
        x=cube(n).astype(np.int32)
        assert x.shape==(200,budget.get(n,200),4)
        b=x.shape[1]
        lr,ld,nr,nd=x.mean(axis=(0,1))/19790
        v=x[:,:,3]-x[:,:,1]
        ci=paired_interval(v,n)
        y=v.sum(axis=1)
        row=dict(snr_db=n,blocks=b,bits_per_fit=b*19790,ls_relay=lr,learned_relay=nr,ls_dest=ld,learned_dest=nd,
            perfect_relay_floor=p,genie_relay=q,genie_dest=lower,
            ls_expected=p+(1-2*p)*lr,learned_expected=p+(1-2*p)*nr,
            dest_change=nd-ld,ci_low=ci[0],ci_high=ci[1],wins=(y<0).sum(),ties=(y==0).sum(),losses=(y>0).sum(),
            blocks_with_different_counts=np.any(v!=0,axis=0).sum(),relative_gain_pct=100*(ld-nd)/ld)
        for m in ('ls','learned'):
            assert abs(row[m+'_expected']-row[m+'_dest'])<.0006
            row[m+'_excess_pct']=100*(row[m+'_expected']/lower-1)
        rows.append(row)
    df=pd.DataFrame(rows)
    df.to_csv('BER_bounds.csv',index=False)
    print(df[['snr_db','blocks','ls_dest','learned_dest','genie_dest','relative_gain_pct','wins','ties','blocks_with_different_counts']].to_string(index=False))
    return df

def plot(df):
    plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.edgecolor':'#97a4ae','text.color':'#162c40','xtick.color':'#324959','ytick.color':'#324959'})
    fig,(ax,bx)=plt.subplots(1,2,figsize=(7.14,2.96))
    fig.subplots_adjust(left=.092,bottom=.29,right=.985,top=.86,wspace=.32)
    s=df.snr_db.to_numpy()
    x=np.linspace(0,20,201)
    t=bounds(x)
    green='#09745e'; navy='#192d49'
    ax.semilogy(x,t[:,0],':',lw=1.6,c=navy)
    ax.semilogy(x,t[:,2],'--',lw=1.35,c=green)
    ax.fill_between(x,t[:,0],t[:,2],color=green,alpha=.08)
    handles=[]
    for name,label,color,marker in [('ls','LS-DFE','#bb4e12','o'),('learned','Learned DFE','#155db1','s')]:
        ax.semilogy(s,df[name+'_expected'],color=color,lw=1.05)
        ax.semilogy(s,df[name+'_dest'],marker,ms=4.4 if name=='ls' else 2.1,mec=color,mew=.95,mfc='none' if name=='ls' else color,ls='none')
        bx.plot(s,df[name+'_excess_pct'],color=color,lw=1.3,marker=marker,ms=3.6,mfc='white' if name=='ls' else color)
        handles.append(Line2D([],[],color=color,lw=1.25,marker=marker,ms=4,mfc='white' if name=='ls' else color,label=label))
    ax.set_ylim(.00185,.54);ax.set_yticks([.002,.005,.01,.02,.05,.1,.2,.5])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v,i:f'{v:g}'))
    ax.set_ylabel('Destination BER');bx.set_ylabel('Excess over genie bound (%)')
    bx.set_ylim(bottom=-2)
    bx.axhline(0,color=green,ls='--',lw=.9)
    for a,title in [(ax,'(a)  End-to-end error'),(bx,'(b)  Distance from the lower bound')]:
        a.set_xlabel('Nominal SNR per hop (dB)')
        a.set_title(title,loc='left',fontsize=8.6,weight='bold',pad=7)
        a.set_xlim(-.35,20.35);a.set_xticks(np.arange(0,21,4))
        a.tick_params(labelsize=7.4,length=2)
        a.set_axisbelow(True);a.grid(True,color='#dee5ea',lw=.55)
    handles.extend([Line2D([],[],color=green,ls='--',lw=1.35,label='Genie lower bound'),Line2D([],[],color=navy,ls=':',lw=1.6,label='Perfect-relay floor')])
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.008),ncol=4,frameon=False,fontsize=7.9,columnspacing=1.65)
    fig.savefig('BER_bounds.pdf',metadata={'CreationDate':None})
    fig.savefig('BER_bounds.png',dpi=260)
if __name__=='__main__':plot(summarize())
