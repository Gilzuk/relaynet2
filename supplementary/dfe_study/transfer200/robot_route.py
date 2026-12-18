"""Regenerate the manuscript route figure without network access."""
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
a=np.load('ca02_track.npz'); b=np.load('ca02_subset.npz')
p=a['pos'][:,:2]; q=b['pos'][:,:2]
t=(a['time']-a['time'][0])/60; u=(b['time']-a['time'][0])/60
g=pd.read_csv('ca02_short_trials.csv').query("normalization=='common' and db==14 and method=='DFE'").sort_values('trial')
assert np.array_equal(g.trial,np.arange(200))
power=10*np.log10(g.power.to_numpy()); k=power.argmin()
assert k==g.dest_errors.to_numpy().argmax()==32
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
f,(ax,r)=plt.subplots(1,2,figsize=(7.02,3.02),gridspec_kw={'width_ratios':[1,1.17]})
f.subplots_adjust(left=.065,right=.982,bottom=.20,top=.86,wspace=.36)
norm=Normalize(0,t[-1]); cmap='viridis'
line=LineCollection(np.stack([p[:-1],p[1:]],axis=1),array=t[:-1],cmap=cmap,norm=norm,linewidths=1.25,rasterized=True)
ax.add_collection(line);ax.scatter(*q.T,c=u,cmap=cmap,norm=norm,s=8,edgecolors='black',linewidths=.32)
ax.set(xlim=(-11.7,.75),ylim=(-1.6,9.9),xlabel='Local x (m)',ylabel='Local y (m)',aspect='equal')
for j,m,s,off in [(0,'^','Start',(5,5)),(-1,'s','End',(5,-12)),(k,'*','32',(5,-12))]:
 ax.scatter(*q[j],marker=m,s=80 if j==k else 44,color='#cb3415' if j==k else '#111729',edgecolors='white',lw=.65,zorder=5)
 ax.annotate(s,q[j],xytext=off,textcoords='offset points',bbox=dict(fc='white',alpha=.86,ec='none',pad=.6),weight='bold')
r.plot(u,power,color='#98a9b8',lw=.65);r.scatter(u,power,c=u,cmap=cmap,norm=norm,s=9,edgecolor='k',lw=.2)
r.scatter(u[k],power[k],marker='*',s=90,color='#cb3415',zorder=5)
r.annotate('32   /   4 min 09 s\n'+f'{power[k]:.1f} dB',(u[k],power[k]),xytext=(8,-14),arrowprops=dict(arrowstyle='-',color='#cb3415'),color='#a2260c',weight='bold')
r.set(xlim=(-.35,22.9),ylim=(-17,10),xlabel='Elapsed time (min)',ylabel='Relative channel power (dB)')
for z,title in [(ax,'(a)   Robot trajectory'),(r,'(b)   Selected snapshots')]:
 z.set_title(title,loc='left',fontsize=9,weight='bold');z.grid(alpha=.22);z.set_axisbelow(True)
f.savefig('robot_route.pdf',dpi=440);f.savefig('robot_route.png',dpi=240)
