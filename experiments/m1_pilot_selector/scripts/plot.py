"""Figures from results/*.csv only.  python plot.py"""
from common import *
import csv
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':'#191919','axes.labelcolor':'#666666','xtick.color':'#666666','ytick.color':'#191919',
    'axes.edgecolor':'#e7e7e7','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'pdf.fonttype':42})
BLUE,ORANGE,AQUA='#257de0','#f47230','#00b894'
rd=lambda f:list(csv.DictReader(open(ROOT/'results'/f)))
S=CFG['snr_db_primary']; files=[]; t0=time.time()
def save(fig,name):
    for e in('png','pdf'):
        p=ROOT/'results'/f'{name}.{e}'; fig.savefig(p,dpi=200,bbox_inches='tight',metadata={'CreationDate':None} if e=='pdf' else None); files.append(p)
rows=[r for r in rd('per_family.csv') if int(r['snr'])==S and int(r['fit'])==0]
fig,ax=plt.subplots(figsize=(7.2,4.4)); y=np.arange(len(rows))[::-1]+np.repeat([.8,.4,0],4)
for r,v in zip(rows,y): ax.plot([float(r['TT']),float(r['NN'])],[v,v],color='#e7e7e7',lw=1.5,zorder=1)
for c,col,mk,face,lab in [('TT',BLUE,'o',BLUE,'TT: trellis at both nodes'),('TN',AQUA,'s','white','TN: trellis relay, neural destination'),('NT',AQUA,'D',AQUA,'NT: neural relay, trellis destination'),('NN',ORANGE,'^',ORANGE,'NN: neural DFE at both nodes')]:
    ax.scatter([float(r[c]) for r in rows],y+{'TN':.13,'NT':-.13}.get(c,0),marker=mk,s=34,facecolor=face,edgecolor=col,lw=1.2,zorder=3,label=lab)
name={0:'static',1000:'T = 1000',50:'T = 50',2:'T = 2'}
ax.set_yticks(y,[f"L = {r['L']}, {name[int(r['T'])]}" for r in rows]); ax.tick_params(length=0); ax.set_xlim(0); ax.grid(axis='x',color='#e7e7e7',lw=.7); ax.set_axisbelow(True)
ax.set_xlabel(f'End-to-end BER at {S} dB per hop'); ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.45,-.13),fontsize=8.5)
save(fig,'fig_combinations_by_family'); plt.close(fig)
con=[r for r in rd('contrasts.csv') if r['reference']=='best_fixed' and r['fit']=='0' and r['policy'] in('selector_joint','channel_oracle','oracle')]
lab={'selector_joint':'Pilot-only selector','channel_oracle':'Channel oracle\n(ignores noise luck)','oracle':'Per-block oracle'}
fig,axs=plt.subplots(1,3,figsize=(7.6,2.2),sharex=True,sharey=True); snrs=sorted({int(r['snr']) for r in con})
lo=min(100*float(r['rel_lo']) for r in con); hi=max(100*float(r['rel_hi']) for r in con); w=hi-lo
for ax,s in zip(axs,snrs):
    for v,k in zip((2,1,0),lab):
        r=next(q for q in con if int(q['snr'])==s and q['policy']==k); a,b,c=[100*float(r[u]) for u in('relative','rel_lo','rel_hi')]
        ax.plot([b,c],[v,v],color=BLUE,lw=2,solid_capstyle='round',zorder=2); ax.scatter([a],[v],s=34,color=BLUE,zorder=3); ax.text(a,v+.24,f'{a:+.2f}%'.replace('-','\u2212') if abs(a)>0 else '0',ha='center',fontsize=8,bbox=dict(facecolor='white',edgecolor='none',pad=1),zorder=4)
    ax.axvline(0,color='#666666',lw=.8,zorder=1); ax.set_title(f'{s} dB per hop',fontsize=9,loc='left'); ax.grid(axis='x',color='#e7e7e7',lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0)
axs[0].set_yticks((2,1,0),lab.values()); axs[0].set_ylim(-.5,2.6); axs[0].set_xlim(lo-.12*w,hi+.12*w); axs[1].set_xlabel('BER relative to the best fixed combination, % (95% interval)')
save(fig,'fig_selector_vs_fixed'); manifest('final','figures',files,{},t0)
