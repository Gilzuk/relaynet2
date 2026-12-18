import pandas as pd,numpy as np,matplotlib.pyplot as plt
r=pd.read_csv('confirmation_stats.csv').query("metric=='relay'")
d=pd.read_csv('confirmation.csv')
s=pd.read_csv('summary.csv')
fig=plt.figure(figsize=(8.5,9));ink='#19304a';teal='#007468';red='#b35121'
def text(y,msg,size=10,b=False):fig.text(.09,y,msg,fontsize=size,color=ink,weight='bold' if b else 'normal')
text(.95,'RELAYNET    /    ADAPTIVE DFE                                        SINGLE-CARRIER STUDY',10,True)
text(.89,'A small gain under strong saturation',21,True)
text(.83,'The neural controller adjusts the NLMS step size. It leaves the decision rule intact.\nThe 14-setting screen was followed by 1,000 fresh paired blocks at A = 0.65.',11)
text(.773,'Relay error difference per million payload bits, neural minus comparator',11,True)
ax=fig.add_axes([.24,.51,.68,.22])
for j,row in r.reset_index(drop=True).iterrows():
 ax.errorbar(row.delta*1e6,3-j,xerr=[[1e6*(row.delta-row.low)],[1e6*(row.high-row.delta)]],fmt='o',capsize=4,color=teal if row.high<0 else red)
ax.set_yticks(range(4),['Affine','Margin','Variable step','Fixed step'])
ax.axvline(0,color=ink,lw=1);ax.set_ylim(-.5,3.5);ax.spines[['top','left','right']].set_visible(False)
text(.44,'Negative values favor the neural controller. Pointwise 95% paired bootstrap intervals.\n120 × 60 m hall, 20 Hz, 14 dB per hop. The destination always uses a fixed-step DFE.',10)
text(.36,'Cost per correct destination bit in the same 1,000 blocks',12,True)
stats=[]
for m,h in d.groupby('method'):
 extra={'Fixed':0,'Margin':4*15904,'VSS':4*20000+4*15904,'Affine':9*20000+11*15904,'NN':9*20000+47*15904}[m]
 ops=(279*20000+extra-94*h.skipped).sum()/(15904*len(h)-h.dest.sum())
 stats.append([m,h.relay.mean()/15904,h.dest.mean()/15904,ops,h.mean_step.mean(),h.skipped.mean()/15904])
a=pd.DataFrame(stats,columns='method relay_BER dest_BER units mean_step skip_fraction'.split())
a.to_csv('confirmation_cost.csv',index=False);print(a)
for i,row in enumerate([['Controller','Relay BER','Dest. BER','Units / bit']]+[[k.method,f'{k.relay_BER:.6f}',f'{k.dest_BER:.6f}',f'{k.units:.1f}'] for k in a.itertuples()]):
 for x,label in zip([.09,.37,.58,.79],row):fig.text(x,.315-i*.035,label,size=10,color=ink,weight='bold' if i==0 or row[0]=='NN' else 'normal')
text(.065,'The operation proxy counts relay arithmetic, comparisons and absolute values with equal weight.\nIt excludes training, memory traffic and destination computation. No hardware times are used.',9)
fig.savefig('RelayNet_NLMS_Control.pdf');fig.savefig('preview.png',dpi=70)
