import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from scipy.stats import binomtest
d=pd.read_csv('nr_trials.csv')
assert len(d)==1600 and not d.duplicated(['scs','snr','neural','trial']).any()
assert (d.end_fail>=d.crc_fail).all()
d['bad']=(d.errors>0).astype(int)
rows=[]
for (scs,snr),h in d.groupby(['scs','snr']):
 a,b=[g.sort_values('trial').reset_index(drop=True) for _,g in h.groupby('neural')]
 assert np.array_equal(a.trial,b.trial) and len(a)==200
 w=sum(b.end_fail<a.end_fail);l=sum(b.end_fail>a.end_fail)
 rows.append([scs,snr,a.errors.mean()/1032,b.errors.mean()/1032,a.bad.sum(),b.bad.sum(),a.end_fail.sum(),b.end_fail.sum(),w,l,binomtest(w,w+l).pvalue if w+l else 1])
s=pd.DataFrame(rows,columns='kHz dB relay_BER_base relay_BER_nn relay_bad_base relay_bad_nn end_bad_base end_bad_nn nn_wins nn_losses paired_p'.split())
print(s.to_string(index=False));s.to_csv('summary.csv',index=False)
print(d.groupby(['scs','neural'])[['metric_us','decoder_us']].median())
print('undetected',sum(d.bad!=d.crc_fail))
fig,axs=plt.subplots(1,2,figsize=(10,4.7))
for ax,(scs,g) in zip(axs,s.groupby('kHz')):
 for j,(name,c,label) in enumerate([('base','#12665e','Pilot LS'),('nn','#bb5521','LS + learned correction')]):
  x=np.arange(2)+.18*(2*j-1)
  bars=ax.bar(x,g['end_bad_'+name]/2,width=.34,color=c,label=label)
  ax.bar_label(bars,fmt='%.1f%%',padding=3)
 ax.set_xticks([0,1],['5 dB','14 dB']);ax.set_title({30:'FR1   /   3.5 GHz   /   30 kHz',120:'FR2   /   28 GHz   /   120 kHz'}[scs],loc='left',fontsize=11)
 ax.set_ylim(0,min(110,s[['end_bad_base','end_bad_nn']].max().max()/2+15));ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('End-to-end block failures (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(.5,.045))
fig.suptitle('Two-hop OFDM with NR LDPC   |   200 paired trials per condition',fontweight='bold')
fig.text(.5,.02,'Nominal SNR per hop. A relay CRC failure counts as a lost block. Custom pilot grid.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.14,1,.94]);fig.savefig('NR_side_study.pdf');fig.savefig('preview.png',dpi=85)
