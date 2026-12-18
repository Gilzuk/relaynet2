import pandas as pd,numpy as np,matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
d=pd.read_csv('test_front.csv').query("model=='roll'")
r=pd.read_csv('validation.csv').query("model=='roll'")
keys=['Slow','Medium','Fast','Strong','Jump','LowSNR','HighSNR']
labels=['5 Hz','20 Hz','70 Hz','Strong saturation','Phase jump','10 dB','18 dB']
colors=['#006d68','#bb4c21'];ink='#19314b'
fig=plt.figure(figsize=(8.5,11))
def title(f,t,sub):
 f.text(.08,.946,'RELAYNET    /    SELECTIVE NLMS                                              TEST    /    600 PAIRED BLOCKS',color=colors[0],weight='bold',size=10)
 f.text(.08,.895,t,weight='bold',size=19,color=ink)
 f.text(.08,.842,sub,color=ink,size=10.5)
title(fig,'Classical control cost less at matched QoS','Both families met the target in 19 of 35 scenario–target pairs. Neural control required\n3.5–5.6% more relay operations per correct destination bit in those 19 comparisons.')
ax=fig.add_axes([.25,.38,.67,.35]);ax.set_xlim(-.5,4.5);ax.set_ylim(6.5,-.5)
for i,tag in enumerate(keys):
 for j,(x,y) in enumerate([(.001,.9),(.005,.9),(.01,.9),(.01,.8),(.02,.6)]):
  a=r[(r.tag==tag)&(r.limit==x)&(r.minimum==y)].set_index('family')
  c,b=a.loc['Classical'],a.loc['Neural']
  if c.status.startswith('pass') and b.status.startswith('pass'):
   label=f'+{100*(b.cost/c.cost-1):.1f}%';bg='#d5eee9'
  elif c.status.startswith('pass'):label='C only';bg='#b7dcd6'
  else:label='—';bg='#eff2f5'
  ax.add_patch(plt.Rectangle((j-.49,i-.48),.98,.96,color=bg))
  ax.text(j,i,label,ha='center',va='center',color=ink,weight='bold')
ax.set_yticks(range(7),labels);ax.set_xticks(range(5),['0.001\n90%','0.005\n90%','0.01\n90%','0.01\n80%','0.02\n60%'])
ax.xaxis.tick_top();ax.tick_params(length=0,pad=7);ax.spines[:].set_visible(False)
fig.text(.25,.792,'Mean BER ceiling and minimum share of blocks below or at that ceiling',size=9,color=ink)
fig.text(.08,.32,'Cells show the neural cost premium. C only means only the selected classical controller\npassed. A dash means neither family cleared both stages.',size=10,color=ink)
fig.text(.08,.26,'How to read the comparison',size=13,color=ink,weight='bold')
fig.text(.08,.13,'Each family used its lowest-cost qualifying calibration setting, frozen before test analysis.\nThe 35 cells share samples and include repeated controller pairs. They are not independent.\n\nAt 20 Hz and 14 dB with strong saturation, Skip-Eco and NN-Eco met the 0.01 / 80% target.\nNN-Eco lowered mean BER from 0.006432 to 0.006168 at a cost of 185.8 versus 176.8 units.\nThe two pass rates were 83.7% and 83.5%, respectively.',size=10,color=ink,linespacing=1.35)
fig.text(.08,.06,'Simulated uncoded BPSK. Equal-weight operation model with rolling energy. No timing or power claims.',color=ink,size=9)
with PdfPages('RelayNet_Pareto_QoS.pdf') as pdf:
 pdf.savefig(fig);fig.savefig('overview.png',dpi=90)
 f,axes=plt.subplots(4,2,figsize=(8.5,11));f.subplots_adjust(left=.105,right=.95,bottom=.10,top=.79,hspace=.63,wspace=.28)
 title(f,'Where lower BER costs more','Lower left is better. Lines join nondominated measured settings across both families.\nThe plots use test means only. Page 1 also requires a minimum block pass rate.')
 for ax,key,label in zip(axes.flat,keys,labels):
  g=d[d.tag==key];h=g[g.pareto].sort_values('cost')
  ax.plot(h.cost,1000*h.ber,lw=1,color='#8c9aa5',zorder=1)
  for m,col,mark in zip(['Classical','Neural'],colors,['o','^']):
   a=g[g.family==m];ax.scatter(a.cost,1000*a.ber,c=col,marker=mark,s=34,zorder=2)
  ax.set_title(label,loc='left',color=ink,size=10,weight='bold');ax.spines[['right','top']].set_visible(False);ax.grid(alpha=.2);ax.set_xlim(168,265);ax.tick_params(labelsize=8)
 ax=axes.flat[-1];ax.axis('off')
 ax.legend(handles=[Line2D([],[],color=col,marker=mk,label=nm,linestyle='none') for col,mk,nm in zip(colors,['o','^'],['Classical','Neural'])],loc='upper left',frameon=False)
 ax.text(.03,.06,'Default 14 dB per hop, 20 Hz, A = 1.2.\nStrong saturation uses A = 0.65.\nThe phase jump is 45 degrees.',transform=ax.transAxes,size=9,color=ink)
 f.text(.02,.47,'Destination errors per 1,000 payload bits',rotation=90,va='center',color=ink);f.text(.5,.045,'Relay operation units per correct destination bit',ha='center',color=ink)
 pdf.savefig(f);f.savefig('fronts.png',dpi=100)
