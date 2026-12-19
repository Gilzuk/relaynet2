"""Report observed error rates with matched panel axes."""
import pandas as pd
import matplotlib.pyplot as plt
a=pd.read_csv('coded_summary.csv')
fig,axes=plt.subplots(1,2,figsize=(7.1,2.95),sharey=True,layout='constrained')
for ax,case,title in zip(axes,['slow','ETU'],['(a)  64 paths, 70 Hz','(b)  ETU, 70 Hz']):
 for m,l,col,s in zip(['DFE+soft','NN2+soft','NN2+hard','NN2+NN'],['DFE + soft Viterbi','NN2 + soft Viterbi','NN2 + hard Viterbi','NN2 + parity readout'],['#344155','#087d77','#a85414','#3458c6'],['o-','s--','^:','D-']):
  b=a[(a.case==case)&(a.chain==m)]
  assert len(b)==13
  ax.semilogy(b.snr,b.dest.where(b.dest>0),s,c=col,label=l,lw=1.4,ms=3.2)
 ax.set(title=title,xlabel='Nominal SNR per hop (dB)',xticks=range(8,21,2))
 ax.tick_params(labelsize=8)
 ax.grid(alpha=.22)
axes[0].set_ylabel('Destination information BER')
axes[1].legend(fontsize=7,loc='lower left',frameon=False)
fig.savefig('coded.pdf')
fig.savefig('coded.png',dpi=180)
