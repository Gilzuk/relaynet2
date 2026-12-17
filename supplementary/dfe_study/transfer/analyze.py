"""Summarize the crossed seed-by-block design. Run from this directory."""
from study import cases
import pandas as pd
import numpy as np
df=pd.read_csv("counts.csv")
assert len(df)==28000 and not df.duplicated(['case','seed','block']).any()
assert set(df.seed)==set(range(4101,4121)) and set(df.block)==set(range(200))
assert set(df.case)==set(cases)
df=df.set_index(['case','seed','block']).sort_index().astype(float)/19790
assert df.min().min()>=0 and df.max().max()<=1
g=np.random.default_rng(77231)
W=g.multinomial(20,np.ones(20)/20,size=10000)/20
B=g.multinomial(200,np.ones(200)/200,size=10000)/200
def bounds(v):
    return np.quantile(((W@v)*B).sum(axis=1),[.025,.975])
out=[];rows=[]
labels=['Reference','$A=0.70$','$A=0.45$','Signed tap','Complex taps','Phase drift','Hard clip']
for case,label in zip(cases,labels):
    t=df.loc[case]
    a,b,c,d=t.mean()
    v=(t.pc_dest-t.ls_dest).unstack().values
    if case=='reference': ref=v.copy()
    lo,hi=bounds(v); l,h=bounds(v-ref)
    wins=int((v.mean(1)<0).sum())
    out.append([case,a,c,b,d,d-b,lo,hi,wins,(v-ref).mean(),l,h])
    rows.append(f'{label} & {b:.5f} & {d:.5f} & ${d-b:+.5f}$ & [${lo:+.5f}$, ${hi:+.5f}$] & {wins} '+r'\\')
summary=pd.DataFrame(out,columns='case ls_relay pc_relay ls_dest pc_dest difference lower upper wins interaction int_lo int_hi'.split())
print(summary.to_string(index=False))
summary.to_csv('summary.csv',index=False)
df.groupby(level=['case','seed']).mean().to_csv('seeds.csv')
open('transfer_rows.tex','w').write('\n'.join(rows)+'\n')
print('reference by draw',ref.mean(1))

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,(ax,bx)=plt.subplots(1,2,figsize=(7.05,2.75),layout='constrained',gridspec_kw={'width_ratios':[1,1.28]})
plt.rcParams.update({'pdf.fonttype':42})
blue='#105783'; red='#a04320'
g=df.loc['reference'].groupby(level='seed').mean()
ax.plot([.027,.044],[.027,.044],color='.5',ls='--',lw=.9)
ax.scatter(g.ls_dest,g.pc_dest,color=blue,s=15)
ax.set(xlim=(.027,.044),ylim=(.027,.044),xlabel='LS-DFE mean BER',ylabel='Learned DFE mean BER')
ax.set_xticks([.028,.032,.036,.040,.044])
ax.set_yticks(ax.get_xticks())
ax.set_aspect('equal')
ax.text(.05,.9,'20 paired fits',transform=ax.transAxes,color=blue,fontsize=8)
ax.set_title('(a) Reference channel',fontsize=9)
bx.axvline(0,lw=.9,ls='--',color='.4')
for i,row in summary.iterrows():
    y,l,h=1000*row[['difference','lower','upper']].to_numpy(dtype=float)
    bx.errorbar(y,-i,xerr=[[y-l],[h-y]],color=blue if y<0 else red,fmt='o',ms=4,capsize=2)
bx.set_yticks(-np.arange(len(labels)),labels)
bx.set_xlabel('Learned DFE minus LS-DFE (BER × 1,000)')
bx.set_title('(b) Paired differences by condition',fontsize=9)
bx.set_xlim(-17,60)
bx.set_ylim(-6.6,.65)
for axis in [ax,bx]:
    axis.set_axisbelow(True)
    axis.grid(alpha=.2)
    axis.spines[['right','top']].set_visible(False)
    axis.tick_params(labelsize=7)
    axis.xaxis.label.set_size(8)
    axis.yaxis.label.set_size(8)
fig.savefig('transfer.pdf',metadata={'CreationDate':None})
fig.savefig('transfer.png',dpi=220)
