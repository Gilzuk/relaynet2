"""Figure from results/summary.csv only.  python plot.py [dev]"""
from base import *
import csv, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'text.color':'#191919','axes.labelcolor':'#555555','xtick.color':'#555555','ytick.color':'#555555','axes.edgecolor':'#cfcfcf','axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
pre='dev_' if 'dev' in sys.argv else ''; rows=list(csv.DictReader(open(ROOT2/'results'/f'{pre}summary.csv')))
def panel(ax,mode,metric,items,ylabel):
    for k,lab,col,mk,*ls in items:
        r=sorted((int(q['snr']),float(q['value']),float(q['lo']),float(q['hi'])) for q in rows if (q['mode'],q['metric'],q['system'])==(mode,metric,k) and float(q['value'])>0)
        if not r: continue
        x,y,lo,hi=map(np.array,zip(*r)); ax.fill_between(x,np.maximum(lo,1e-9),hi,color=col,alpha=.15,lw=0); ax.plot(x,y,color=col,marker=mk,ls=ls[0] if ls else '-',lw=2,ms=6,mec='white',mew=1,label=lab)
    ax.set_yscale('log'); ax.grid(axis='y',color='#ebebeb',lw=.7); ax.set_axisbelow(True); ax.tick_params(length=0); ax.set_ylabel(ylabel); ax.legend(frameon=False,fontsize=8,loc='lower left')
fig,(a,b)=plt.subplots(1,2,figsize=(9.2,4.1))
panel(a,'uncoded','dest_ber',[('L','linear DFE','#eda100','v'),('V','Volterra DFE','#1baf7a','s'),('N','compact network (paper)','#2a78d6','o'),('W','ViterbiNet, online','#4a3aa7','D'),('T','trellis, learned table','#008300','^')],'BER at the destination')
a.set_title('No decoding at the relay: same receiver at both nodes',fontsize=9,loc='left'); a.set_xticks([5,10,15])
panel(b,'coded','block_failures',[('N_hard/T3','network, forwards symbols','#2a78d6','o',':'),('T_hard/T3','trellis, forwards symbols','#008300','^',':'),('N_dec/T3','network, relay decodes','#2a78d6','o','--'),('T_dec/T3','trellis, relay decodes','#008300','^','--'),('T3_dec/T3','trellis, relay decodes with iterations','#008300','^','-')],'Fraction of blocks with an error')
b.set_title('Coded link: same strong destination, relay changes',fontsize=9,loc='left'); b.set_xticks(C2['snr_db_coded']['all']); b.set_ylim(2e-5,1.6)
for x in (a,b): x.set_xlabel('SNR per hop (dB)')
fig.tight_layout(w_pad=2.5)
for e in ('png','pdf'): fig.savefig(ROOT2/'results'/f'{pre}fig_strong_relays.{e}',dpi=200,metadata={'CreationDate':None} if e=='pdf' else None)
