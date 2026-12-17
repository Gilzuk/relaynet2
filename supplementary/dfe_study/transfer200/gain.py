"""Analyze the reference-channel paired comparison, rechecking archived counts."""
from compare_bounds import cube, grid
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=pd.read_csv('BER_bounds.csv')
assert d.snr_db.tolist()==grid
rates=np.array([cube(n).mean(axis=(0,1))/19790 for n in grid])
np.testing.assert_allclose(rates,d[['ls_relay','ls_dest','learned_relay','learned_dest']],atol=1e-14)
r,e,s,f=rates.T
p=.5*(1-1/np.sqrt(1+10**(-d.snr_db.to_numpy()/10)))
a=p+(1-2*p)*r
b=p+(1-2*p)*s
assert np.all(r>0) and np.all(a>0)
g=1-s/r
w=(1-2*p)*r/a
pred=g*w
obs=1-f/e
np.testing.assert_allclose(pred,1-b/a,atol=1e-14)
np.testing.assert_allclose(obs*100,d.relative_gain_pct,atol=1e-11)
t=pd.DataFrame(dict(snr_db=grid,relay_gain_pct=100*g,relay_weight_pct=100*w,
    predicted_gain_pct=100*pred,observed_gain_pct=100*obs,residual_pp=100*(obs-pred)))
t.to_csv('gain_decomposition.csv',index=False)
print(t.iloc[[0,10,-1]],max(abs(t.residual_pp)))
plt.rcParams.update({'pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#899ba9','text.color':'#152943'})
fig,(l,h)=plt.subplots(1,2,figsize=(7.12,2.65))
fig.subplots_adjust(bottom=.21,top=.85,left=.075,right=.98,wspace=.29)
for a,title in [(l,'(a)  Factors in the gain'),(h,'(b)  End-to-end BER reduction')]:
    a.set_title(title,loc='left',weight='bold',fontsize=8.6,pad=8)
    a.set_xlabel('Nominal SNR per hop (dB)')
    a.set_xlim(-.4,20.4);a.set_xticks([0,5,10,15,20])
    a.grid(True,color='#dee5ea',lw=.56);a.set_axisbelow(True);a.tick_params(length=2,labelsize=7.5)
l.plot(grid,100*g,'o-',ms=3.2,color='#155db1',label='Relay gain',lw=1.5)
l.plot(grid,100*w,'s--',ms=3.2,mfc='white',color='#bb4e12',label='Relay weight',lw=1.3)
l.set_ylim(-2,83);l.set_yticks([0,20,40,60,80]);l.set_ylabel('Percent')
h.plot(grid,100*pred,'-',lw=1.7,color='#09745e',label='Product')
h.plot(grid,100*obs,'o',color='#192d49',ms=3.6,mfc='white',mew=.85,label='Simulated')
h.set_ylim(-.23,10.3);h.set_yticks([0,2,4,6,8,10]);h.set_ylabel('Destination gain (%)')
h.annotate('8.37% at 10 dB',xy=(10,100*obs[10]),xytext=(11.6,9.25),fontsize=7.6,ha='center',arrowprops=dict(arrowstyle='-',lw=.65,color='#192d49'))
l.legend(loc='upper left',ncol=2,frameon=False,fontsize=7,columnspacing=1.3)
h.legend(loc='upper left',frameon=False,fontsize=7)
fig.savefig('gain_decomposition.pdf',metadata={'CreationDate':None})
fig.savefig('gain_decomposition.png',dpi=250)
