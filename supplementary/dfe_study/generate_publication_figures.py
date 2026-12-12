from pathlib import Path
import pandas as pd,numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent; o=p/'publication_figures'; o.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':160,'font.family':'DejaVu Serif'})
colors=['#545454','#9B7040','#167D79','#1B4D79','#8F4866','#7793B5']
d=pd.read_csv(p/'RelayNet_DFE_summary.csv');fig,ax=plt.subplots(figsize=(7,3.5))
for j,n in enumerate(['Slicer-DF','LMS','DFE-LMS','DFE-LS','MLP-hard','MLP-soft']):
 t=d[d.method==n].sort_values('snr_db'); ax.semilogy(t.snr_db,t.destination_ber.where(t.destination_errors>0),'o-',label=n,color=colors[j],lw=1.7,ms=4)
ax.set(xlabel='Nominal per-hop $E_s/N_0$ (dB)',ylabel='Destination BER',xticks=np.arange(0,17,2));ax.grid(alpha=.22,which='both');ax.legend(ncol=2,fontsize=9);fig.tight_layout();fig.savefig(o/'linear_isi.pdf');plt.close(fig)
d=pd.read_csv(p/'RelayNet_Composite_DFE_summary.csv');fig,ax=plt.subplots(figsize=(7,3.45))
for j,n in enumerate(['Pilot LMS','Pilot DFE-LMS','Warm LMS','Warm DFE-LMS']):
 t=d[d.method==n];ax.errorbar(t.pilots,t.ber,yerr=t.ci95,marker='o',capsize=2,label=n,color=colors[j],lw=1.5)
for j,n in enumerate(['MLP-IQ hard','Blind warm DFE (20 samples)']):
 t=d[d.method==n].iloc[0];ax.axhline(t.ber,ls='--',color=colors[4+j],label=n+' (0 pilots)');ax.axhspan(t.ber-t.ci95,t.ber+t.ci95,color=colors[4+j],alpha=.10)
ax.set(xscale='log',yscale='log',xlabel='Known pilot symbols per block',ylabel='Common-payload BER',xticks=[5,10,20,50,100,200]);ax.set_xticklabels([5,10,20,50,100,200]);ax.grid(alpha=.22,which='both');ax.legend(ncol=2,fontsize=8);fig.tight_layout();fig.savefig(o/'pilot_sweep.pdf');plt.close(fig)
d=pd.read_csv(p/'RelayNet_Robustness_summary.csv');fig,axs=plt.subplots(2,2,figsize=(7.0,4.7));names=['DFE damped','Nonlinear DFE midpoint','DFE fixed two taps','MLP frozen hard','MLP matched hard']
for ax,axis in zip(axs.ravel(),['SNR','Saturation','Taps','Uncertainty']):
 t=d[d.axis==axis];vals=sorted(t.value.unique());pos=np.arange(len(vals));
 for j,n in enumerate(names):
  q=t[t.method==n].set_index('value').reindex(vals); ax.plot(pos,q.ber,marker='o',ms=3,lw=1.5,color=colors[j],label=n)
 ax.set_xticks(pos,['$\\infty$' if np.isinf(v) else f'{v:g}' for v in vals]);ax.set_yscale('log');ax.set_xlabel({'SNR':'Nominal SNR (dB)','Saturation':'Saturation amplitude','Taps':'ISI tap count','Uncertainty':'Tap-range multiplier'}[axis]);ax.set_ylabel('BER');ax.grid(alpha=.2,which='both')
handles,labels=axs[0,0].get_legend_handles_labels();fig.legend(handles,labels,ncol=3,loc='upper center',fontsize=8,frameon=False);fig.tight_layout(rect=[0,0,1,.88]);fig.savefig(o/'sensitivity.pdf');plt.close(fig)
