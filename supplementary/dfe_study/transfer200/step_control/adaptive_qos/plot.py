import pandas as pd,numpy as np,matplotlib.pyplot as plt
s=pd.read_csv('repeat_summary.csv').set_index('method')
f,ax=plt.subplots(1,2,figsize=(10,4.9))
labels=['Fixed','Skip-Balanced','Margin-Balanced','NN-Balanced','NN-Safe']
y=np.arange(len(labels))
v=s.loc[labels];col=['#40576d','#91a1ac','#627b91','#097565','#aa4a16']
for a,data,title in zip(ax,[v.dest_BER*1e6,v.rolling_cost],['Destination errors per million bits','Relay units per correct bit']):
 a.barh(y,data,color=col,height=.6);a.invert_yaxis();a.set_yticks(y,labels if a==ax[0] else []);a.spines[:].set_visible(False);a.tick_params(length=0);a.set_xticks([]);a.set_xlim(0,data.max()*1.21);a.set_title(title,loc='left',weight='bold',fontsize=11)
 for i,t in enumerate(data):a.text(t+data.max()*.02,i,format(t,',.1f'),va='center',fontsize=10)
f.suptitle('Adaptive NLMS   /   2,000 fresh paired blocks under strong saturation',fontsize=14,weight='bold')
f.text(.04,.10,'14 dB per hop   /   20 Hz   /   A = 0.65    •    Both panels favor smaller values. Costs assume rolling energy updates.',fontsize=10)
f.text(.04,.045,'NN-Balanced skipped 57.4% of payload updates and used the network on 9.1% of symbols. See paired intervals in the archive.',fontsize=9)
f.tight_layout(rect=(0,.14,1,.93));f.savefig('Adaptive_NLMS_QoS.pdf');f.savefig('preview.png',dpi=80)
