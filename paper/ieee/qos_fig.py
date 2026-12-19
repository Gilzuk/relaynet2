import matplotlib.pyplot as plt,pandas as pd
from matplotlib.lines import Line2D
d=pd.read_csv('../../supplementary/dfe_study/transfer200/step_control/adaptive_qos/pareto/test_front.csv').query("model=='roll'")
plt.rcParams.update({'font.size':8,'pdf.fonttype':42})
fig,axs=plt.subplots(2,4,figsize=(7.05,3.16))
for ax,key,title in zip(axs.flat,['Slow','Medium','Fast','Strong','LowSNR','HighSNR','Jump'],['5 Hz','20 Hz','70 Hz','Strong saturation','10 dB','18 dB','Phase change']):
 g=d[d.tag==key]
 h=g[g.pareto].sort_values('cost')
 ax.plot(h.cost,h.ber*1000,color='#657483',lw=.85,zorder=2)
 for name,c,m in [('Classical','#006c78','o'),('Neural','#bc4305','^')]:
  v=g[g.family==name]
  ax.scatter(v.cost,v.ber*1000,color=c,marker=m,s=17,edgecolors='white',linewidth=.35,zorder=3,label=name)
 ax.set_title(title,fontsize=8.5,pad=3)
 ax.spines[['top','right']].set_visible(False)
 ax.set_xticks([180,220,260]);ax.set_xlim(169,265);ax.tick_params(length=2,pad=2,labelsize=7);ax.grid(axis='y',color='#dee5ea',lw=.5)
ax=axs.flat[-1];ax.axis('off')
a,b=axs.flat[0].get_legend_handles_labels()
ax.legend(a+[Line2D([],[],color='#657483')],b+['Pareto frontier'],frameon=False,loc='center left',handlelength=1.3)
fig.subplots_adjust(left=.097,right=.99,bottom=.145,top=.92,hspace=.55,wspace=.47)
fig.text(.01,.54,'Destination BER × 1,000',rotation=90,va='center')
fig.text(.53,.016,'Relay operation units per correct destination bit',ha='center')
fig.savefig('figures/qos_front.pdf')
