"""Figure from results/summary.csv only.  python plot.py"""
from m3 import *
import csv, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
TEAL,ORANGE,PLUM='#006c78','#bc4305','#7b3f8c'
D={(r['cell'],int(r['pilots']),r['receiver']):float(r['destination_ber']) for r in csv.DictReader(open(ROOT3/'results'/'summary.csv')) if r['snr']=='10' and r['window']=='frame'}
IT=[('N_broad','Learned DFE',ORANGE,'o',':'),('W_broad','ViterbiNet, online',PLUM,'D',':'),('T_broad','Trellis, stored averages',TEAL,'s',':'),('neural','Trellis, neural estimate',ORANGE,'o','-'),('rapp','Trellis, amplifier-law fit',TEAL,'^','-'),('genie','Trellis, channel known','#222222','x','-')]
T=dict(familiar='(a) Familiar',covered='(b) Broad set',stronger='(c) Stronger echoes, saturation',otherlaw='(d) Other amplifier law')
fig,ax=plt.subplots(1,4,figsize=(7.05,2.75),layout='constrained')
for a,c in zip(ax,CELLS):
    for k,lab,col,mk,ls in IT: a.loglog(PILOTS,[D[c,P,k] for P in PILOTS],color=col,marker=mk,ls=ls,lw=1.2,ms=4,label=lab)
    a.set_title(T[c],fontsize=7.5); a.set_xlabel('Pilots'); a.set_xticks(PILOTS,[str(P) for P in PILOTS]); a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); a.grid(axis='y',alpha=.25)
ax[0].set_ylabel('Destination BER'); fig.legend(*ax[0].get_legend_handles_labels(),frameon=False,fontsize=7.5,ncol=3,loc='outside lower center')
for e in ('png','pdf'): fig.savefig(ROOT3/'results'/f'fig_unfamiliar.{e}',dpi=200,metadata={'CreationDate':None} if e=='pdf' else None)
