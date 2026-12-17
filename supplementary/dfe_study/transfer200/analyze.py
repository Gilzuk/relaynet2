from archive import read, cases, metrics, np, pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.right':False,'axes.spines.top':False})
g=np.random.default_rng(77231)
def draws(n):return g.multinomial(n,np.ones(n)/n,size=10000)/n
W,B=draws(200),draws(200)
def bounds(v):
    return np.quantile(((W@v)*B).sum(axis=1),[.025,.975])
out=[];rows=[];seeds=[];snrs=[0,5,10,20]
labels=['Reference','$A=0.70$','$A=0.45$','Signed tap','Complex taps','Phase drift','Hard clip']
for snr in snrs:
    cube=read(snr).astype(np.int64)
    for case,label,t in zip(cases,labels,cube):
        a,b,c,d=t.mean(axis=(0,1))/19790
        delta=t[:,:,3]-t[:,:,1]
        v=delta/19790
        if case=='reference': ref=v.copy()
        lo,hi=bounds(v); l,h=bounds(v-ref)
        wins=int((delta.sum(1)<0).sum());ties=int((delta.sum(1)==0).sum())
        out.append([snr,case,a,c,b,d,d-b,lo,hi,wins,ties,(v-ref).mean(),l,h,v[20:].mean(),(delta[20:].sum(1)<0).sum()])
        sub=pd.DataFrame(t.mean(1)/19790,columns=metrics)
        sub['seed']=range(4101,4301);sub['snr']=snr;sub['case']=case;seeds.append(sub)
        if snr==10: paired=sub if case=='reference' else paired
        prec=8 if snr==20 else 5
        rows.append(f'{label} & {b:.{prec}f} & {d:.{prec}f} & ${d-b:+.{prec}f}$ & [${lo:+.{prec}f}$, ${hi:+.{prec}f}$] & {wins} '+r'\\')
summary=pd.DataFrame(out,columns='snr case ls_relay pc_relay ls_dest pc_dest difference lower upper wins ties interaction int_lo int_hi new180_difference new180_wins'.split())
summary.to_csv('summary.csv',index=False)
pd.concat(seeds).to_csv('seeds.csv',index=False)
open('transfer_rows.tex','w').write('\n'.join(rows[14:21])+'\n')
open('snr_rows.tex','w').write('\n'.join((r'\midrule ' if i in [7,21] else '')+str(snrs[i//7])+' & '+row for i,row in enumerate(rows) if i//7!=2)+'\n')
print(summary.query('case=="reference"').to_string(index=False))
fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(7.12,2.47),layout='constrained',gridspec_kw={'width_ratios':[1,1,1.17]})
blue='#125782';red='#a84623'
ax.plot([.031,.040],[.031,.040],color='.45',ls='--',lw=.85)
ax.scatter(paired.ls_dest,paired.pc_dest,color=np.where(paired.pc_dest<paired.ls_dest,blue,red),s=8,alpha=.65,linewidths=0)
ax.set(xlim=(.031,.040),ylim=(.031,.040),xlabel='LS-DFE mean BER',ylabel='Learned DFE mean BER')
ax.set_xticks([.032,.035,.038]);ax.set_yticks(ax.get_xticks())
ax.set_title('(a) 200 pairs at 10 dB',fontsize=8)
r=summary.query('case=="reference"')
bx.semilogy(snrs,r.ls_dest,'o--',color=red,ms=4,label='LS-DFE')
bx.semilogy(snrs,r.pc_dest,'s-',color=blue,ms=3,label='Learned')
bx.set_xticks(snrs);bx.set_xlabel('Per-hop SNR (dB)');bx.set_ylabel('Destination BER')
bx.legend(fontsize=6.5,loc='lower left',frameon=False)
bx.set_title('(b) Reference channel',fontsize=8)
cx.axvline(0,lw=.9,ls='--',color='.4')
for i,row in summary.query('snr==10').reset_index(drop=True).iterrows():
    y,l,h=1000*row[['difference','lower','upper']].to_numpy(dtype=float)
    cx.errorbar(y,-i,xerr=[[y-l],[h-y]],color=blue if y<0 else red,fmt='o',ms=3,capsize=2)
cx.set_yticks(-np.arange(len(labels)),labels)
cx.set_xlabel('BER difference × 1,000')
cx.set_title('(c) Transfer at 10 dB',fontsize=8)
cx.set_xlim(-14,54);cx.set_ylim(-6.55,.55)
for axis in [ax,bx,cx]:
    axis.set_axisbelow(True);axis.grid(alpha=.2);axis.tick_params(labelsize=7)
fig.savefig('transfer.pdf',metadata={'CreationDate':None})
fig.savefig('transfer.png',dpi=220)
