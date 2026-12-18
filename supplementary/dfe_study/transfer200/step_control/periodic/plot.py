import pandas as pd,matplotlib.pyplot as plt
d=pd.read_csv('matched.csv').set_index('method')
fig,ax=plt.subplots(figsize=(8.2,4.6))
for k,t in d.iterrows():
 x=t.units;y=t.dest_BER*1e6
 color='#ae431c' if k=='Event' else '#007b75' if k.startswith('NN') else '#384c61'
 ax.scatter(x,y,s=76,color=color)
 ax.annotate({'NN1':'Every symbol','Event':'Low confidence','NN8':'Every 8','NN16':'Every 16','NN32':'Every 32'}.get(k,k),(x,y),xytext=(-7 if k=='NN1' else 6,5),ha='right' if k=='NN1' else 'left',textcoords='offset points',color=color,weight='bold')
ax.spines[['right','top']].set_visible(False);ax.set_ylim(6560,6700);ax.set_xlim(349,416)
ax.set_xlabel('Relay operation units per correct destination bit');ax.set_ylabel('Destination errors per million payload bits')
ax.set_title('NLMS step control   /   1,000 paired blocks',loc='left',weight='bold',pad=15)
ax.grid(alpha=.22);ax.set_axisbelow(True)
fig.text(.1,.03,'14 dB per hop   /   20 Hz   /   A = 0.65   /   Lower values are better on both axes',fontsize=9)
fig.tight_layout(rect=[0,.06,1,1]);fig.savefig('RelayNet_Periodic_Control.pdf');fig.savefig('preview.png',dpi=90)
