import numpy as np,pandas as pd,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
O=Path(__file__).resolve().parent
s=pd.read_csv(O/'RelayNet_Robustness_summary.csv')
raw=pd.read_csv(O/'RelayNet_Robustness_raw.csv');raw['ber']=raw.errors/raw.bits
from scipy.stats import t
# Matched baseline uses the identical seed-101 original-family model, not a fresh training run.
for axis,val in [('Saturation',1.2),('Taps',3),('Uncertainty',1)]:
 a=raw[(raw.axis==axis)&(raw.value==val)&(raw.method=='MLP frozen hard')&(raw.seed==101)].ber
 s=pd.concat([s,pd.DataFrame([dict(axis=axis,value=val,method='MLP matched hard',ber=a.mean(),ci95=t.ppf(.975,len(a)-1)*a.std(ddof=1)/np.sqrt(len(a)))])],ignore_index=True)
fig,axs=plt.subplots(2,2,figsize=(12.8,8.7))
methods=[('DFE damped','Fixed linear DFE','#236F83','o','-'),('Nonlinear DFE midpoint','Nonlinear DFE (nominal Rapp)','#137B52','s','-'),('DFE fixed two taps','Fixed 2-feedback DFE','#87939D','x',':'),('MLP frozen hard','Frozen MLP (3 seeds)','#A5532B','^','-'),('MLP matched hard','Retrained MLP (1 seed)','#7C4BA5','D','--')]
for ax,axis in zip(axs.flat,['SNR','Saturation','Taps','Uncertainty']):
 g=s[s.axis==axis];vals=sorted(g.value.unique());pos=np.arange(len(vals))
 for m,label,c,mk,ls in methods:
  if m=='DFE fixed two taps' and axis!='Taps':continue
  h=g[g.method==m].set_index('value').reindex(vals);y=h.ber.to_numpy();ci=h.ci95.to_numpy()
  if np.isnan(y).all():continue
  ax.plot(pos,y,color=c,marker=mk,ls=ls,label=label,lw=1.9,ms=5);ax.fill_between(pos,np.maximum(y-ci,1e-6),y+ci,color=c,alpha=.09)
 ax.set_xticks(pos,['∞' if np.isinf(v) else f'{v:g}' for v in vals]);ax.set_xlabel({'SNR':'Nominal SNR per hop (dB)','Saturation':'Rapp saturation amplitude (lower = stronger)','Taps':'ISI tap count','Uncertainty':'Tap-range half-width multiplier'}[axis]);ax.set_ylabel('Destination BER');ax.set_yscale('log');ax.grid(True,alpha=.22,which='both')
 ax.set_title({'SNR':'A. SNR sweep','Saturation':'B. Amplifier saturation','Taps':'C. Channel memory','Uncertainty':'D. Tap uncertainty'}[axis],loc='left',fontweight='bold')
handles={}
for ax in axs.flat:
 for h,l in zip(*ax.get_legend_handles_labels()):handles[l]=h
fig.legend(handles.values(),handles.keys(),loc='upper center',bbox_to_anchor=(.5,.94),ncol=3,fontsize=10,frameon=False)
fig.suptitle('No-training DFE vs 169-parameter MLP | fresh channel realizations',y=.985,fontsize=16,fontweight='bold')
fig.text(.5,.015,'50 independent blocks per condition; shaded bands: pointwise 95% block-level CIs. Other sweeps at 10 dB. Nonlinear DFE knows nominal saturation; no true tap/phase realization.',ha='center',fontsize=9)
fig.tight_layout(rect=[0,.035,1,.85]);fig.savefig(O/'RelayNet_Robustness_BER.png',dpi=180)
