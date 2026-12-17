import numpy as np,pandas as pd,matplotlib.pyplot as plt
a=pd.read_csv('BER_bounds.csv')
v=np.load('nominal_sweep.npz')
a['viterbi_errors']=[int(v[str(n)].sum()) for n in a.snr_db]
assert all(len(v[str(n)])==m for n,m in zip(a.snr_db,a.blocks))
a['viterbi_relay']=a.viterbi_errors/a.bits_per_fit
p=a.perfect_relay_floor
for k in ['ls','learned','viterbi']:
 e=p+(1-2*p)*a[k+'_relay']
 if k!='viterbi':np.testing.assert_allclose(e,a[k+'_expected'],atol=1e-13)
 a[k+'_expected']=e
 a[k+'_gain_pct']=100*(1-e/a.ls_expected)
out=a[['snr_db','blocks','bits_per_fit','ls_relay','learned_relay','viterbi_relay','ls_expected','learned_expected','viterbi_expected','learned_gain_pct','viterbi_gain_pct','perfect_relay_floor','viterbi_errors']]
out.to_csv('reference_snr.csv',index=False)
print(out.iloc[:,[0,6,7,8,9,10]].round(7).to_string(index=False))
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(7.1,2.85))
for k,c,m,label in [('ls','#494f5c','s','LS-DFE'),('learned','#0067b3','o','Learned DFE'),('viterbi','#b44919','^','Nominal Viterbi')]:
 for j in (0,1):
  if j and k=='ls':continue
  ax[j].plot(a.snr_db,a[k+('_gain_pct' if j else '_expected')],color=c,marker=m,lw=1.3,ms=3.4,label=label,markerfacecolor='white' if k=='ls' else c)
ax[0].plot(a.snr_db,p,ls=':',color='#007a61',label='Perfect relay',lw=1.4)
ax[0].set_yscale('log')
for j,t in enumerate(['(a)  Destination BER','(b)  BER reduction relative to LS-DFE (%)']):
 ax[j].set_title(t,loc='left',fontsize=8.5,weight='bold');ax[j].grid(axis='y',alpha=.25)
 ax[j].set_xticks(np.arange(0,21,2));ax[j].set_xlabel('Nominal SNR per hop (dB)')
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=4,frameon=False)
fig.subplots_adjust(bottom=.30,left=.08,right=.98,top=.87,wspace=.23)
fig.savefig('reference_snr.pdf');fig.savefig('reference_snr.png',dpi=260)
